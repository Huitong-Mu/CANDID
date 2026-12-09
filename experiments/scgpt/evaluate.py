"""Score the three Figure 8 models on identical perturbations and cell draws."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import anndata as ad
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances
from sklearn.model_selection import train_test_split


def freeze_distribution_reference(root: Path) -> None:
    """Replay the completed historical diagnostic run's sampling stream."""
    out = root / "step7"
    out.mkdir(exist_ok=True)
    order = pd.read_csv(root / "step5/full/training_cell_order.tsv", sep="\t")
    data = ad.read_h5ad(root / "data/processed/replogle_k562_essential/perturb_processed.h5ad")
    data = data[order.cell_id].copy()
    labels = order.condition.to_numpy()
    train, validation = train_test_split(
        np.arange(len(labels)), test_size=0.2, random_state=42, stratify=labels,
    )
    matrix = data.X.toarray() if hasattr(data.X, "toarray") else np.asarray(data.X)
    pca = PCA(50, svd_solver="randomized", random_state=42).fit(matrix[train])
    projected = pca.transform(matrix)
    rng = np.random.default_rng(42)
    rng.choice(validation, min(6000, len(validation)), replace=False)
    for label in sorted(set(labels) - {"ctrl"}):
        rng.integers(np.count_nonzero(labels == "ctrl"), size=np.count_nonzero(labels == label))
    reference = rng.choice(train, min(2000, len(train)), replace=False)
    distances = pairwise_distances(projected[reference], squared=True)
    bandwidth = float(np.median(distances[np.triu_indices(len(reference), 1)]))
    meta = np.load(root / "step6/row_metadata.npz")
    indices = {}
    for label in sorted(np.unique(meta["perturbation"])):
        rows = np.flatnonzero(meta["perturbation"] == label)
        indices[label] = rng.choice(rows, min(256, len(rows)), replace=False)
    np.savez(out / "pca.npz", components=pca.components_, mean=pca.mean_)
    np.savez_compressed(out / "distribution_row_indices.npz", **indices)
    (out / "distribution_protocol.json").write_text(json.dumps({
        "PCA_dimensions": 50, "PCA_fit_cells": len(train),
        "bandwidth_squared": bandwidth, "cap": 256, "seed": 42,
        "sampling": "Replay of the completed diagnostic run with classifier draws skipped",
    }, indent=2) + "\n")


def score(root: Path) -> pd.DataFrame:
    sys.path.insert(0, str(root / "refs/PerturbSeqPredBenchmark"))
    from scgpt.utils import compute_perturbation_metrics

    data = ad.read_h5ad(root / "data/processed/replogle_k562_essential/perturb_processed.h5ad")
    control = data[data.obs.condition == "ctrl"].copy()
    meta = np.load(root / "step6/row_metadata.npz")
    truth = np.load(root / "step6/truth.npy", mmap_mode="r")
    labels = meta["perturbation"]
    conditions = sorted(np.unique(labels))
    assert np.array_equal(meta["gene_id"], control.var_names.astype(str))
    actual_means = np.array([np.asarray(truth[labels == label], dtype=np.float64).mean(0)
                             for label in conditions])
    pca = np.load(root / "step7/pca.npz")
    components, mean = pca["components"], pca["mean"]
    center = mean.reshape(1, -1) @ components.T
    protocol = json.loads((root / "step7/distribution_protocol.json").read_text())
    bandwidth = protocol["bandwidth_squared"]
    indices = np.load(root / "step7/distribution_row_indices.npz")

    def project(values, rows):
        return np.asarray(values[rows]) @ components.T - center

    def kernel(left, right):
        return np.exp(-pairwise_distances(left, right, squared=True) / (2 * bandwidth))

    frames = []
    for model, path in {
        "random": root / "step6/random_prediction.npy",
        "hard": root / "step6/candid_prediction.npy",
        "soft": root / "step8/evaluation/soft_prediction.npy",
    }.items():
        prediction = np.load(path, mmap_mode="r")
        assert prediction.shape == truth.shape and len(conditions) == 273
        means = np.array([np.asarray(prediction[labels == label], dtype=np.float64).mean(0)
                          for label in conditions])
        raw = compute_perturbation_metrics(
            {"pert_cat": np.array(conditions), "truth": actual_means, "pred": means},
            control, return_raw=True,
        )
        # The published utility omits DE metrics with all-zero observed DE20 means.
        de_table = control.uns["rank_genes_groups_cov_all"]
        gene_ids = np.asarray(control.var_names)
        applicability = []
        for label, values in zip(conditions, actual_means):
            key_parts = next(iter(de_table)).split("_")
            if len(key_parts) != 3:
                raise ValueError("The DE reference keys differ from the published protocol.")
            key = "_".join([key_parts[0], label, key_parts[2]])
            selected = pd.Index(gene_ids).get_indexer(de_table[key][:20])
            if (selected < 0).any():
                raise ValueError("The reference DE20 genes are absent from the gene order.")
            applicability.append(bool(np.any(values[selected] != 0)))
        valid_de = np.array(applicability)
        frame = pd.DataFrame({"perturbation": conditions, "model": model,
                              "test_cells": [np.count_nonzero(labels == label) for label in conditions],
                              "de20_applicable": valid_de})
        for metric in ("pearson", "pearson_de", "pearson_delta", "pearson_de_delta"):
            valid = valid_de if metric in {"pearson_de", "pearson_de_delta"} else np.ones(len(conditions), bool)
            if len(raw[metric]) != valid.sum():
                raise ValueError(f"Unexpected metric coverage for {metric}.")
            frame[metric] = np.nan
            frame.loc[valid, metric] = raw[metric]
        mmd, variance, counts = [], [], []
        for label in conditions:
            rows = indices[label]
            observed, predicted = project(truth, rows), project(prediction, rows)
            tt, pp, cross = kernel(observed, observed), kernel(predicted, predicted), kernel(observed, predicted)
            n = len(rows)
            mmd.append((tt.sum() - np.trace(tt) + pp.sum() - np.trace(pp)) / (n * (n - 1)) - 2 * cross.mean())
            variance.append(predicted.var(0).sum() / observed.var(0).sum())
            counts.append(n)
        frame["distribution_cells"], frame["MMD2"], frame["PCA_variance_ratio"] = counts, mmd, variance
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--freeze-distribution", action="store_true")
    args = parser.parse_args()
    root = args.workspace.resolve()
    if args.freeze_distribution:
        freeze_distribution_reference(root)
    scores = score(root)
    out = root / "step8/evaluation"
    out.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out / "per_perturbation.csv", index=False)
    metrics = ["pearson", "pearson_de", "pearson_delta", "pearson_de_delta", "MMD2", "PCA_variance_ratio"]
    overall = scores.groupby("model")[metrics].agg(["mean", "count"])
    overall.columns = ["_".join(column) for column in overall.columns]
    overall.to_csv(out / "overall.csv")
    rows = []
    for metric in metrics:
        wide = scores.pivot(index="perturbation", columns="model", values=metric)
        for base in ("random", "hard"):
            delta = (wide.soft - wide[base]).dropna()
            rows.append({"metric": metric, "comparison": f"soft_minus_{base}",
                         "wilcoxon_p_descriptive": wilcoxon(delta).pvalue})
    pd.DataFrame(rows).to_csv(out / "paired_comparisons.csv", index=False)


if __name__ == "__main__":
    main()
