#!/usr/bin/env python
"""Export direct expression-space ITE baselines."""

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
from scipy import sparse


METHODS = (
    "Random Pairing",
    "Distribution Pairing",
    "Cell-type-stratified Mean Difference",
)


def dense_float32(matrix):
    if sparse.issparse(matrix):
        matrix = matrix.toarray()
    return np.asarray(matrix, dtype=np.float32)


def log1p_normalize_total(matrix, target_sum=1e4):
    matrix = dense_float32(matrix)
    totals = matrix.sum(axis=1, keepdims=True)
    totals[totals <= 0] = 1.0
    return np.log1p(matrix / totals * float(target_sum)).astype(np.float32)


def write_ite(matrix, source, treated_indices, output, method, metadata, extra_obs=None):
    obs = source.obs.iloc[treated_indices].copy()
    if extra_obs:
        for key, values in extra_obs.items():
            obs[key] = values
    result = ad.AnnData(X=matrix.astype(np.float32), obs=obs, var=source.var.copy())
    result.obs_names = source.obs_names[treated_indices]
    result.uns["method"] = method
    result.uns["ITE_definition"] = metadata["ITE_definition"]
    result.uns["evaluation_scale"] = "log1p_normalize_total_1e4"
    result.uns["run_parameters"] = metadata
    output.parent.mkdir(parents=True, exist_ok=True)
    result.write_h5ad(output, compression="gzip")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adata", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--class-key", default="group")
    parser.add_argument("--condition-key", default="Groups")
    parser.add_argument("--control-label", default="1")
    parser.add_argument("--treated-label", default="2")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    source_path = Path(args.adata).resolve()
    output_root = Path(args.out_dir).resolve()
    outputs = {
        method: output_root / method / f"{source_path.stem}_ite.h5ad"
        for method in METHODS
    }
    if not args.force and all(path.exists() for path in outputs.values()):
        print(f"skip existing pairing baselines for {source_path.stem}", flush=True)
        return

    source = ad.read_h5ad(source_path)
    source.obs_names_make_unique()
    source.var_names_make_unique()
    for key in (args.class_key, args.condition_key):
        if key not in source.obs:
            raise KeyError(f"{key!r} is absent from {source_path}")

    expression = log1p_normalize_total(source.X)
    classes = source.obs[args.class_key].astype(str).to_numpy()
    conditions = source.obs[args.condition_key].astype(str).to_numpy()
    treated_indices = np.flatnonzero(conditions == str(args.treated_label))
    rng = np.random.default_rng(args.seed)

    random_ite = np.empty((len(treated_indices), source.n_vars), dtype=np.float32)
    distribution_ite = np.empty_like(random_ite)
    stratified_mean_difference_ite = np.empty_like(random_ite)
    paired_control_names = np.empty(len(treated_indices), dtype=object)
    control_counts = {}
    treated_counts = {}

    # Every treated cell is compared only with controls of the same cell class.
    # The local simulations contain at least as many controls as treated cells in
    # every class, so Random Pairing is a one-to-one draw without replacement.
    for cell_class in np.unique(classes[treated_indices]):
        treated_global = treated_indices[classes[treated_indices] == cell_class]
        control_global = np.flatnonzero(
            (classes == cell_class) & (conditions == str(args.control_label))
        )
        if not len(control_global):
            raise ValueError(f"No control cells for {args.class_key}={cell_class!r}")
        control_counts[str(cell_class)] = int(len(control_global))
        treated_counts[str(cell_class)] = int(len(treated_global))
        if len(control_global) >= len(treated_global):
            matched = rng.permutation(control_global)[: len(treated_global)]
        else:
            # General fallback for other datasets; not used by the present ten seeds.
            matched = rng.choice(control_global, size=len(treated_global), replace=True)

        output_rows = np.searchsorted(treated_indices, treated_global)
        treated_expression = expression[treated_global]
        random_ite[output_rows] = treated_expression - expression[matched]
        distribution_ite[output_rows] = treated_expression - expression[control_global].mean(axis=0)
        stratified_mean_difference_ite[output_rows] = (
            treated_expression.mean(axis=0) - expression[control_global].mean(axis=0)
        )
        paired_control_names[output_rows] = source.obs_names[matched].to_numpy()

    common = {
        "class_key": args.class_key,
        "condition_key": args.condition_key,
        "control_label": str(args.control_label),
        "treated_label": str(args.treated_label),
        "seed": int(args.seed),
        "control_counts_by_class": control_counts,
        "treated_counts_by_class": treated_counts,
        "expression_scale": "log1p(normalize_total=1e4)",
    }
    random_meta = {
        **common,
        "sampling": "one-to-one within-class without replacement when possible",
        "ITE_definition": "treated cell expression - randomly paired same-class control expression",
    }
    distribution_meta = {
        **common,
        "ITE_definition": "treated cell expression - mean expression of all same-class controls",
    }
    stratified_mean_difference_meta = {
        **common,
        "ITE_definition": (
            "mean treated expression within cell class - mean control expression "
            "within cell class; the class-level effect is assigned to every treated cell "
            "in that class"
        ),
        "uses_counterfactual_truth": False,
    }
    write_ite(
        random_ite,
        source,
        treated_indices,
        outputs["Random Pairing"],
        "Random Pairing",
        random_meta,
        extra_obs={"paired_control": paired_control_names},
    )
    write_ite(
        distribution_ite,
        source,
        treated_indices,
        outputs["Distribution Pairing"],
        "Distribution Pairing",
        distribution_meta,
    )
    write_ite(
        stratified_mean_difference_ite,
        source,
        treated_indices,
        outputs["Cell-type-stratified Mean Difference"],
        "Cell-type-stratified Mean Difference",
        stratified_mean_difference_meta,
    )
    for method, metadata in (
        ("Random Pairing", random_meta),
        ("Distribution Pairing", distribution_meta),
        ("Cell-type-stratified Mean Difference", stratified_mean_difference_meta),
    ):
        run_path = output_root / method / f"{source_path.stem}_run.json"
        with run_path.open("w", encoding="utf-8") as handle:
            json.dump(metadata, handle, ensure_ascii=False, indent=2)
    print(f"saved expression-space baselines for {source_path.stem}", flush=True)


if __name__ == "__main__":
    main()
