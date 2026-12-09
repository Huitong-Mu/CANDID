"""Summarize the frozen Step 8 scores and test matched perturbation differences."""
from hashlib import sha256
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import scipy
from scipy.stats import wilcoxon

import argparse
SOURCE = None
OUT = None
MODELS = {"random": "Random", "hard": "Hard OT", "soft": "Soft Sampling"}
ALL_METRICS = {
    "pearson": "Pearson",
    "pearson_de": "Pearson DE",
    "pearson_delta": "Pearson Δ",
    "pearson_de_delta": "Pearson Δ DE",
    "MMD2": "无偏 MMD²",
    "PCA_variance_ratio": "PCA 方差比",
}
FOCUS = {"pearson_delta": 1, "pearson_de_delta": 1, "MMD2": -1}
COLORS = {"random": "#65758B", "hard": "#8B62A3", "soft": "#007E79"}
EXPECTED = {metric: 258 if "de" in metric.split("_") else 273 for metric in ALL_METRICS}


def hashes():
    return {path: sha256(path.read_bytes()).hexdigest() for path in SOURCE.rglob("*") if path.is_file()}


def analyze():
    before = hashes()
    scores = pd.read_csv(SOURCE / "evaluation/per_perturbation.csv")
    assert set(scores.model) == set(MODELS)
    assert len(scores) == 273 * len(MODELS)
    assert not scores.duplicated(["perturbation", "model"]).any()
    assert scores.groupby("perturbation").model.nunique().eq(len(MODELS)).all()
    verified_means = pd.read_csv(SOURCE / "evaluation/overall.csv").set_index("model")
    summary, statistics, changes = [], [], []
    for metric, label in ALL_METRICS.items():
        wide = scores.pivot(index="perturbation", columns="model", values=metric)
        assert wide.notna().nunique(axis=1).eq(1).all(), f"Unequal coverage for {metric}"
        wide = wide.dropna()
        assert len(wide) == EXPECTED[metric]
        means = wide.mean()
        assert np.allclose(means, verified_means.loc[means.index, f"{metric}_mean"], atol=1e-12, rtol=1e-7)
        summary.append({"metric": metric, "label": label, "n": len(wide), **means.to_dict()})
        if metric not in FOCUS:
            continue

        signed = wide["soft"] - wide["random"]
        improvement = signed * FOCUS[metric]
        n_improved = int((improvement > 0).sum())
        test = wilcoxon(signed.to_numpy(), zero_method="wilcox", alternative="two-sided", method="auto")
        statistics.append({
            "metric": metric,
            "label": label,
            "n_pairs": len(wide),
            "n_improved": n_improved,
            "n_worsened": int((improvement < 0).sum()),
            "n_tied": int((improvement == 0).sum()),
            "improved_percent": 100 * n_improved / len(wide),
            "mean_change_soft_minus_random": signed.mean(),
            "median_change_soft_minus_random": signed.median(),
            "relative_change_percent": 100 * signed.mean() / abs(means["random"]),
            "wilcoxon_W": test.statistic,
            "p_two_sided": test.pvalue,
        })
        changes.append(wide.assign(metric=metric, soft_minus_random=signed, improvement=improvement))
    summary = pd.DataFrame(summary).set_index("metric")
    statistics = pd.DataFrame(statistics).set_index("metric")
    p = statistics["p_two_sided"].sort_values()
    statistics["p_holm"] = np.minimum(1, np.maximum.accumulate(p * np.arange(len(p), 0, -1)))
    changes = pd.concat(changes).reset_index()

    step8 = pd.read_csv(SOURCE / "evaluation/paired_comparisons.csv")
    step8 = step8[step8.comparison.eq("soft_minus_random")].set_index("metric")
    assert np.allclose(statistics["p_two_sided"], step8.loc[statistics.index, "wilcoxon_p_descriptive"])
    summary.to_csv(OUT / "model_summary.csv")
    statistics.to_csv(OUT / "paired_statistics.csv")
    changes.to_csv(OUT / "perturbation_changes.csv", index=False)
    assert before == hashes(), "Step 8 results changed during analysis"




if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores-dir", type=Path, default=Path(__file__).with_name("reference"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    # The historical analysis expects an evaluation child directory.
    SOURCE = args.scores_dir.parent if args.scores_dir.name == "evaluation" else args.scores_dir
    if not (SOURCE / "evaluation/per_perturbation.csv").is_file():
        SOURCE = args.output_dir / "_inputs"
        (SOURCE / "evaluation").mkdir(parents=True, exist_ok=True)
        import shutil
        for name in ("per_perturbation.csv", "overall.csv", "paired_comparisons.csv"):
            shutil.copyfile(args.scores_dir / name, SOURCE / "evaluation" / name)
    OUT = args.output_dir
    OUT.mkdir(parents=True, exist_ok=True)
    analyze()
