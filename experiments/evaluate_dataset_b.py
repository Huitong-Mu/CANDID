#!/usr/bin/env python3
"""Evaluate Dataset B effect files against the paired Figure 4C/D truth."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata, wilcoxon


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "data/simulation/dataset_b_config.json"
METHOD_ORDER = (
    "CANDID", "CellFlow", "Cradle-VAE", "contrastiveVI", "CellOT", "CINEMA-OT", "CPA",
    "Random Pairing", "Distribution Pairing", "Cell-type-stratified Mean Difference",
)
METRICS = ("RMSE", "Cosine")
TRUTH_LAYERS = ("X0_true", "X1_true")


def dense_float32(matrix) -> np.ndarray:
    return np.asarray(matrix.toarray() if sparse.issparse(matrix) else matrix, dtype=np.float32)


def _log_normalize(matrix, target_sum: float) -> np.ndarray:
    values = dense_float32(matrix)
    totals = values.sum(axis=1, keepdims=True)
    totals[totals <= 0] = 1.0
    return np.log1p(values / totals * target_sum)


def score_ite(source: ad.AnnData, prediction: ad.AnnData, *, target_sum: float = 1e4) -> dict:
    """Score a model's CP10K-log effects on its own scored cells and genes."""
    if not np.isfinite(target_sum) or target_sum <= 0:
        raise ValueError("The normalization target must be finite and positive.")
    if not all(key in source.layers for key in TRUTH_LAYERS):
        raise ValueError("Dataset B truth requires X0_true and X1_true.")
    if not min(prediction.shape):
        raise ValueError("Effect predictions must contain cells and genes.")
    for label, truth_names, prediction_names in (
        ("cell", source.obs_names, prediction.obs_names),
        ("gene", source.var_names, prediction.var_names),
    ):
        if not truth_names.is_unique or not prediction_names.is_unique:
            raise ValueError(f"Truth and prediction must have unique {label} IDs.")
        unknown = prediction_names.difference(truth_names)
        if not unknown.empty:
            raise ValueError(f"Unknown prediction {label} IDs: {unknown[:5].tolist()}")

    aligned = source[prediction.obs_names, prediction.var_names]
    control, treated = (
        _log_normalize(aligned.layers[layer], target_sum) for layer in TRUTH_LAYERS
    )
    truth = treated - control
    predicted = dense_float32(prediction.X)
    if not np.isfinite(predicted).all() or not np.isfinite(truth).all():
        raise ValueError("Predicted or true effects contain non-finite values.")
    rmse = np.sqrt(np.mean(np.square(predicted - truth), dtype=np.float64))

    numerator = np.einsum("ij,ij->i", predicted, truth, dtype=np.float64)
    denominator = np.linalg.norm(predicted, axis=1) * np.linalg.norm(truth, axis=1)
    valid = denominator > 1e-12
    cosine = np.mean(numerator[valid] / denominator[valid]) if valid.any() else np.nan
    return {"RMSE": float(rmse), "Cosine": float(cosine)}


def evaluate(
    data_dir: Path,
    predictions_dir: Path,
    seeds: Sequence[int],
    methods: Sequence[str],
    *,
    target_sum: float = 1e4,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score every selected method and seed and summarize across replicates."""
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Select one or more distinct dataset seeds.")
    if not methods or len(set(methods)) != len(methods):
        raise ValueError("Select one or more distinct prediction methods.")

    rows = []
    for seed in seeds:
        dataset = f"adata{seed}"
        source = ad.read_h5ad(data_dir / f"{dataset}.h5ad")
        if "dataset_seed" not in source.obs or not source.obs["dataset_seed"].eq(seed).all():
            raise ValueError(f"{dataset}.h5ad must contain the expected Dataset B seed {seed}.")

        for method in methods:
            relative_path = Path(method) / f"{dataset}_ite.h5ad"
            path = predictions_dir / relative_path
            prediction = ad.read_h5ad(path)
            try:
                metrics = score_ite(source, prediction, target_sum=target_sum)
            except ValueError as exc:
                raise ValueError(f"{path}: {exc}") from exc
            rows.append({
                "dataset": dataset, "seed": seed, "method": method,
                "n_cells": prediction.n_obs, **metrics, "prediction_file": relative_path.as_posix(),
            })

    detailed = pd.DataFrame(rows)
    aggregated = detailed.groupby("method", sort=False)[list(METRICS)].agg(["mean", "std", "count"])
    summary = pd.DataFrame(index=aggregated.index)
    for metric in METRICS:
        summary[f"{metric}_mean"] = aggregated[metric, "mean"]
        summary[f"{metric}_sd"] = aggregated[metric, "std"]
        summary[f"{metric}_n"] = aggregated[metric, "count"]
        summary[f"{metric}_sem"] = summary[f"{metric}_sd"] / np.sqrt(summary[f"{metric}_n"])
    return detailed, summary.reset_index()


def _discover_methods(predictions_dir: Path) -> list[str]:
    names = {
        folder.name for folder in predictions_dir.iterdir()
        if folder.is_dir() and any(folder.glob("adata*_ite.h5ad"))
    }
    return [name for name in METHOD_ORDER if name in names] + sorted(names.difference(METHOD_ORDER))


def paired_wilcoxon(detailed: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reproduce the per-metric paired Wilcoxon and Holm procedure."""
    methods = [method for method in detailed["method"].unique() if method != "CANDID"]
    differences = []
    tests = []
    for metric in METRICS:
        rows = []
        for method in methods:
            selection = detailed[detailed["method"].isin(["CANDID", method])]
            wide = selection.pivot(index=["dataset", "seed"], columns="method", values=metric)
            if "CANDID" not in wide or method not in wide or wide.isna().any().any():
                raise ValueError(f"Incomplete paired values for {method} and {metric}.")
            delta = wide[method] - wide["CANDID"] if metric == "RMSE" else wide["CANDID"] - wide[method]
            values = delta.to_numpy(dtype=float)
            if not np.isfinite(values).all():
                raise ValueError("Paired metrics must be finite.")
            exact = np.all(values != 0) and len(values) <= 50
            test = wilcoxon(values, zero_method="wilcox", correction=False,
                            alternative="two-sided", method="exact" if exact else "auto")
            ranks = rankdata(np.abs(values[values != 0]), method="average")
            nonzero = values[values != 0]
            plus = float(ranks[nonzero > 0].sum())
            minus = float(ranks[nonzero < 0].sum())
            walsh = [(values[i] + values[j]) / 2 for i in range(len(values))
                     for j in range(i, len(values))]
            definition = f"{method} - CANDID" if metric == "RMSE" else f"CANDID - {method}"
            rows.append({"metric": metric, "reference": "CANDID", "comparator": method,
                         "n_pairs": len(values), "delta_definition": definition,
                         "positive_favors": "CANDID", "mean_delta": float(np.mean(values)),
                         "median_delta": float(np.median(values)),
                         "hodges_lehmann_delta": float(np.median(walsh)),
                         "min_delta": float(np.min(values)), "max_delta": float(np.max(values)),
                         "W_two_sided": float(test.statistic), "W_plus": plus, "W_minus": minus,
                         "rank_biserial_correlation": (plus - minus) / (plus + minus) if plus + minus else np.nan,
                         "p_two_sided": float(test.pvalue),
                         "wilcoxon_method": "two-sided exact" if exact else "two-sided auto",
                         "all_pairs_favor_CANDID": bool(np.all(values > 0))})
            for (dataset, seed), value in delta.items():
                differences.append({"dataset": dataset, "seed": seed, "delta": value,
                                    "metric": metric, "reference": "CANDID",
                                    "comparator": method, "delta_definition": definition,
                                    "positive_favors": "CANDID"})
        if rows:
            p = np.array([row["p_two_sided"] for row in rows])
            order = np.argsort(p)
            adjusted = np.empty_like(p)
            adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p)))))
            for row, q in zip(rows, adjusted):
                row["p_holm_within_metric"] = q
                row["significant_FWER_0.05"] = q < 0.05
                row["significance"] = "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else "ns"
            tests.extend(rows)
    return pd.DataFrame(tests), pd.DataFrame(differences)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Dataset B truth H5AD directory.")
    parser.add_argument("--predictions-dir", type=Path, required=True, help="Method folders with effect H5ADs.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/dataset_b_metrics"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--seeds", nargs="+", type=int, help="Subset of the configured seeds.")
    parser.add_argument("--methods", nargs="+", help="Method folders to score. Defaults to all discovered methods.")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    seeds = config["seeds"] if args.seeds is None else args.seeds
    if set(seeds).difference(config["seeds"]):
        parser.error("--seeds must come from the Dataset B configuration.")
    methods = args.methods or _discover_methods(args.predictions_dir)
    detailed, summary = evaluate(
        args.data_dir, args.predictions_dir, seeds, methods,
        target_sum=config["evaluation_target_sum"],
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    detailed.to_csv(args.output_dir / "counterfactual_truth_metrics_by_seed.csv", index=False)
    summary.to_csv(args.output_dir / "counterfactual_truth_metrics_summary.csv", index=False)
    if "CANDID" in methods and len(methods) > 1:
        tests, differences = paired_wilcoxon(detailed)
        tests.to_csv(args.output_dir / "wilcoxon_signed_rank_RMSE_Cosine.csv", index=False)
        differences.to_csv(args.output_dir / "paired_differences_RMSE_Cosine_by_seed.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
