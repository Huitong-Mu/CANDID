"""Matching ablations that reuse the full CANDID background representation.

``CANDID-NN`` replaces entropy-regularized OT with one nearest control cell
within the same simulated cell state. ``CANDID-NoMatch`` removes latent
matching and OT completely: each treated cell is compared with the unweighted
mean of all control cells in the same cell state. Both variants keep the same
log-normalized gene-expression scale and treated-cell output convention as the
full model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from candid_wo_adv import (
    DEFAULT_ADATA,
    DEFAULT_CANDID_ROOT,
    DEFAULT_OUT_DIR,
    add_candid_to_path,
    log1p_normalize_total,
    read_adata,
    save_ite_h5ad,
    write_matrix_h5ad,
    write_run_metadata,
)


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_FULL_CF = DEFAULT_CANDID_ROOT / "outputs/dataset_b_predictions/CANDID/adata0_background.npy"


def load_full_cf(path: Path, adata: ad.AnnData) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        cf = np.load(path)
    elif path.suffix.lower() == ".h5ad":
        cf = ad.read_h5ad(path).X
    else:
        raise ValueError("full CF input must be .npy or .h5ad")
    cf = np.asarray(cf, dtype=np.float32)
    if cf.ndim != 2 or cf.shape[0] != adata.n_obs:
        raise ValueError(f"Full CF shape {cf.shape} does not match adata.n_obs={adata.n_obs}.")
    return cf


def _masks(adata: ad.AnnData, obs_label: str, ref_label: str, expr_label: str):
    labels = adata.obs[obs_label].astype(str).to_numpy()
    expr_mask = labels == str(expr_label)
    ref_mask = labels == str(ref_label)
    if not expr_mask.any() or not ref_mask.any():
        raise ValueError("Both perturbed and control cells are required.")
    return expr_mask, ref_mask


def _make_ite(
    adata: ad.AnnData,
    ite_matrix: np.ndarray,
    expr_mask: np.ndarray,
    embedding: np.ndarray,
    method: str,
) -> ad.AnnData:
    add_candid_to_path(DEFAULT_CANDID_ROOT)
    from candid.model import make_ari_representation

    ite = ad.AnnData(
        X=np.asarray(ite_matrix, dtype=np.float32),
        obs=adata.obs.loc[expr_mask].copy(),
        var=adata.var.copy(),
    )
    ite.obs_names = adata.obs_names[expr_mask]
    ite.obsm["X_embedding"] = np.asarray(embedding, dtype=np.float32)
    ite.obsm["X_ari"] = make_ari_representation(ite_matrix, n_pcs=15, random_state=42)
    ite.uns["matching_ablation"] = method
    return ite


def estimate_nn_effects(
    *,
    adata: ad.AnnData,
    cf_matrix: np.ndarray,
    obs_label: str,
    ref_label: str,
    expr_label: str,
    preweight_label: str,
    n_neighbors: int,
) -> tuple[np.ndarray, ad.AnnData]:
    expr_mask, ref_mask = _masks(adata, obs_label, ref_label, expr_label)
    expression = np.asarray(adata.X, dtype=np.float32)
    cf_expr, cf_ref = cf_matrix[expr_mask], cf_matrix[ref_mask]
    x_expr, x_ref = expression[expr_mask], expression[ref_mask]
    expr_group = adata.obs.loc[expr_mask, preweight_label].astype(str).to_numpy()
    ref_group = adata.obs.loc[ref_mask, preweight_label].astype(str).to_numpy()

    assignments = np.full((x_expr.shape[0], int(n_neighbors)), -1, dtype=np.int64)
    matched_expression = np.empty_like(x_expr)
    matched_latent = np.empty_like(cf_expr)
    for group in sorted(set(expr_group)):
        query_rows = np.flatnonzero(expr_group == group)
        candidates = np.flatnonzero(ref_group == group)
        if not len(candidates):
            raise ValueError(f"No control cells for {preweight_label}={group!r}.")
        k = min(int(n_neighbors), len(candidates))
        model = NearestNeighbors(n_neighbors=k, metric="euclidean").fit(cf_ref[candidates])
        local = model.kneighbors(cf_expr[query_rows], return_distance=False)
        global_indices = candidates[local]
        assignments[query_rows, :k] = global_indices
        matched_expression[query_rows] = x_ref[global_indices].mean(axis=1)
        matched_latent[query_rows] = cf_ref[global_indices].mean(axis=1)

    ite_matrix = x_expr - matched_expression
    return assignments, _make_ite(adata, ite_matrix, expr_mask, cf_expr - matched_latent, "CANDID-NN")


def estimate_no_match_effects(
    *,
    adata: ad.AnnData,
    cf_matrix: np.ndarray,
    obs_label: str,
    ref_label: str,
    expr_label: str,
    preweight_label: str,
) -> ad.AnnData:
    expr_mask, ref_mask = _masks(adata, obs_label, ref_label, expr_label)
    expression = np.asarray(adata.X, dtype=np.float32)
    cf_expr, cf_ref = cf_matrix[expr_mask], cf_matrix[ref_mask]
    x_expr, x_ref = expression[expr_mask], expression[ref_mask]
    expr_group = adata.obs.loc[expr_mask, preweight_label].astype(str).to_numpy()
    ref_group = adata.obs.loc[ref_mask, preweight_label].astype(str).to_numpy()

    matched_expression = np.empty_like(x_expr)
    matched_latent = np.empty_like(cf_expr)
    for group in sorted(set(expr_group)):
        query_rows = np.flatnonzero(expr_group == group)
        candidates = np.flatnonzero(ref_group == group)
        if not len(candidates):
            raise ValueError(f"No control cells for {preweight_label}={group!r}.")
        matched_expression[query_rows] = x_ref[candidates].mean(axis=0)
        matched_latent[query_rows] = cf_ref[candidates].mean(axis=0)

    ite_matrix = x_expr - matched_expression
    return _make_ite(
        adata,
        ite_matrix,
        expr_mask,
        cf_expr - matched_latent,
        "CANDID-NoMatch",
    )


def _save_variant(
    *,
    method: str,
    ite: ad.AnnData,
    adata: ad.AnnData,
    adata_path: Path,
    out_dir: Path,
    cf: np.ndarray,
    params: dict[str, Any],
    strict_change: str,
    assignments: np.ndarray | None = None,
) -> dict[str, str]:
    method_dir = out_dir / method
    cf_path = method_dir / f"{method}_CF_full_reference.h5ad"
    ite_path = method_dir / f"{method}_ITE.h5ad"
    metadata_path = method_dir / f"{method}_metadata.json"
    write_matrix_h5ad(
        cf,
        cf_path,
        obs=adata.obs,
        obs_names=adata.obs_names,
        var_names=pd.Index([f"CF_{i}" for i in range(cf.shape[1])]),
        uns={"method": method, "source_adata": str(adata_path), "ablation_params": params},
    )
    save_ite_h5ad(ite, ite_path, method=method, source_adata=adata_path, params=params)
    payload = {
        "method": method,
        "cf_h5ad": str(cf_path),
        "ite_h5ad": str(ite_path),
        "strict_change": strict_change,
        "params": params,
    }
    if assignments is not None:
        assignment_path = method_dir / f"{method}_nn_assignments.npy"
        np.save(assignment_path, assignments)
        payload["nn_assignments_npy"] = str(assignment_path)
    write_run_metadata(metadata_path, payload)
    return {"ite_h5ad": str(ite_path), "metadata_json": str(metadata_path)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adata", type=Path, default=DEFAULT_ADATA)
    parser.add_argument("--full-cf", type=Path, default=DEFAULT_FULL_CF)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--obs-label", default="Groups")
    parser.add_argument("--ref-label", default="1")
    parser.add_argument("--expr-label", default="2")
    parser.add_argument("--preweight-label", default="group")
    parser.add_argument("--n-neighbors", type=int, default=1)
    parser.add_argument("--mode", choices=("both", "nn", "no-match"), default="both")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    adata = read_adata(args.adata)
    adata.X = log1p_normalize_total(adata.X)
    cf = load_full_cf(args.full_cf, adata)
    common = {
        "obs_label": args.obs_label,
        "ref_label": str(args.ref_label),
        "expr_label": str(args.expr_label),
        "preweight_label": args.preweight_label,
        "full_cf": str(args.full_cf),
        "expression_scale": "log1p_normalize_total_1e4",
    }
    outputs: dict[str, dict[str, str]] = {}
    if args.mode in {"both", "nn"}:
        assignments, ite = estimate_nn_effects(
            adata=adata,
            cf_matrix=cf,
            obs_label=args.obs_label,
            ref_label=args.ref_label,
            expr_label=args.expr_label,
            preweight_label=args.preweight_label,
            n_neighbors=args.n_neighbors,
        )
        outputs["CANDID-NN"] = _save_variant(
            method="CANDID-NN",
            ite=ite,
            adata=adata,
            adata_path=args.adata,
            out_dir=args.out_dir,
            cf=cf,
            params={**common, "n_neighbors": int(args.n_neighbors)},
            strict_change="Full CANDID representation retained; OT replaced by same-cell-state nearest-neighbor matching.",
            assignments=assignments,
        )
    if args.mode in {"both", "no-match"}:
        ite = estimate_no_match_effects(
            adata=adata,
            cf_matrix=cf,
            obs_label=args.obs_label,
            ref_label=args.ref_label,
            expr_label=args.expr_label,
            preweight_label=args.preweight_label,
        )
        outputs["CANDID-NoMatch"] = _save_variant(
            method="CANDID-NoMatch",
            ite=ite,
            adata=adata,
            adata_path=args.adata,
            out_dir=args.out_dir,
            cf=cf,
            params=common,
            strict_change="Counterfactual cell matching and OT are both removed; treated expression is compared with the unweighted same-cell-state control mean.",
        )
    print(json.dumps(outputs, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
