"""Score saved component ablations on Dataset A or Dataset B."""
from __future__ import annotations
import argparse
from pathlib import Path
import anndata as ad
import pandas as pd
from evaluate_dataset_b import score_ite
from evaluation import evaluate_ite_table

METHODS = {
    "CANDID-Full": "CANDID-Full", "CANDID-w/o-Adv": "CANDID-w-o-Adv",
    "Linear-CANDID": "Linear-CANDID", "CANDID-NoMatch": "CANDID-NoMatch", "CANDID-NN": "CANDID-NN",
}


def paths(root):
    return {name: root / folder / f"{folder}_ITE.h5ad" for name, folder in METHODS.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["a", "b"], required=True)
    parser.add_argument("--data", type=Path, required=True, help="Dataset A H5AD or Dataset B directory.")
    parser.add_argument("--predictions", type=Path, required=True, help="One run directory or parent of adata0..adata9.")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.dataset == "a":
        scores = evaluate_ite_table(paths(args.predictions), args.data,
                                   condition_key="Groups", perturbed_label="2", response_key="Response_state")
        args.out_dir.mkdir(parents=True, exist_ok=True)
        scores.to_csv(args.out_dir / "dataset_a_ablation.csv", index=False)
    else:
        rows = []
        for seed in range(10):
            data = ad.read_h5ad(args.data / f"adata{seed}.h5ad")
            for method, path in paths(args.predictions / f"adata{seed}").items():
                effect = ad.read_h5ad(path)
                rows.append({"seed": seed, "Method": method, **score_ite(data, effect)})
        scores = pd.DataFrame(rows)
        summary = scores.groupby("Method", sort=False)[["RMSE", "Cosine"]].agg(["mean", "std", "count", "sem"])
        summary.columns = [f"{metric}_{'sd' if stat == 'std' else 'n' if stat == 'count' else stat}"
                           for metric, stat in summary.columns]
        args.out_dir.mkdir(parents=True, exist_ok=True)
        scores.to_csv(args.out_dir / "ablation_metrics_by_seed.csv", index=False)
        summary.to_csv(args.out_dir / "ablation_metrics_summary.csv")
    print(scores.to_string(index=False))


if __name__ == "__main__":
    main()
