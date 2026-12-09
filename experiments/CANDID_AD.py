"""Run CANDID on the Alzheimer disease entorhinal-cortex dataset.

The optional SPP1 sensitivity routine follows Supplementary Methods S5 of the
manuscript: six leave-one-pooled-library-out CANDID runs are compared with the
full Alzheimer model at the cell-type level.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from CANDID_runner import fit_and_match, run_candid


AD_POOLS = ("AD1_AD2", "AD3_AD4", "AD5_AD6", "Ct1_Ct2", "Ct3_Ct4", "Ct5_Ct6")


def _coerce_label(value: str):
    return int(value) if str(value).isdigit() else value


def _safe_label(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")


def _dense_vector(matrix) -> np.ndarray:
    if sparse.issparse(matrix):
        matrix = matrix.toarray()
    return np.asarray(matrix).reshape(-1)


def _infer_pool_from_obs_names(adata: ad.AnnData, pool_label: str) -> None:
    """Add pooled-library labels such as AD1_AD2 without inventing donors."""

    pattern = re.compile(r"((?:AD|Ct|ct)\d+_(?:AD|Ct|ct)\d+)")
    pools = []
    for obs_name in adata.obs_names.astype(str):
        match = pattern.search(obs_name)
        pools.append(match.group(1).replace("ct", "Ct") if match else "unknown")
    adata.obs[pool_label] = pd.Categorical(pools)


def _gene_effect_table(ite: ad.AnnData, gene: str, pool_label: str, celltype_label: str) -> pd.DataFrame:
    if gene not in ite.var_names:
        raise ValueError(f"{gene!r} is absent from the CANDID ITE gene space.")
    missing = [key for key in (pool_label, celltype_label) if key not in ite.obs]
    if missing:
        raise KeyError(f"ITE obs is missing required columns: {missing}")
    return pd.DataFrame(
        {
            "cell_id": ite.obs_names.astype(str),
            "pool": ite.obs[pool_label].astype(str).to_numpy(),
            "cell_type": ite.obs[celltype_label].astype(str).to_numpy(),
            f"{gene}_effect": _dense_vector(ite[:, gene].X).astype(float),
        }
    )


def _summarize_pool_balanced_effects(
    effect_table: pd.DataFrame,
    *,
    gene: str,
    min_cells_per_pool_celltype: int,
    min_pools_per_celltype: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    effect_col = f"{gene}_effect"
    pool_celltype = (
        effect_table.groupby(["pool", "cell_type"], observed=True)
        .agg(n_cells=(effect_col, "size"), median_effect=(effect_col, "median"))
        .reset_index()
    )
    pool_celltype["eligible"] = pool_celltype["n_cells"] >= min_cells_per_pool_celltype
    eligible = pool_celltype.loc[pool_celltype["eligible"]].copy()
    summary = (
        eligible.groupby("cell_type", observed=True)
        .agg(
            n_eligible_pools=("pool", "nunique"),
            median_effect=("median_effect", "median"),
            q1_effect=("median_effect", lambda x: x.quantile(0.25)),
            q3_effect=("median_effect", lambda x: x.quantile(0.75)),
            fraction_positive=("median_effect", lambda x: float(np.mean(np.asarray(x) > 0))),
        )
        .reset_index()
    )
    summary["eligible"] = summary["n_eligible_pools"] >= min_pools_per_celltype
    summary = summary.sort_values("median_effect", ascending=False).reset_index(drop=True)
    return pool_celltype, summary


def _run_candid_adata(
    adata: ad.AnnData,
    *,
    output_prefix: Path,
    obs_label: str,
    ref_label,
    expr_label,
    preweight_label: str | None,
    epochs: int,
    latent_dim: int,
    smoothness: float,
    seed: int,
    profile: str,
) -> ad.AnnData:
    cf_path = output_prefix.with_name(output_prefix.name + "_cf.npy")
    ite_path = output_prefix.with_name(output_prefix.name + "_ite.h5ad")
    _, _, ite = fit_and_match(
        adata, profile=profile, obs_label=obs_label, ref_label=ref_label, expr_label=expr_label,
        output_path=cf_path, preweight_label=preweight_label, max_epochs=epochs,
        latent_dim=latent_dim, seed=seed, transport_overrides={"smoothness": smoothness},
    )
    ite.write_h5ad(ite_path, compression="gzip")
    return ite


def run_spp1_pool_leave_one_out(
    *,
    adata_path: Path,
    out_dir: Path,
    obs_label: str,
    ref_label: str,
    expr_label: str,
    pool_label: str,
    celltype_label: str,
    target_gene: str,
    epochs: int,
    latent_dim: int,
    smoothness: float,
    eps: float,
    min_cells_per_pool_celltype: int,
    min_pools_per_celltype: int,
    seed: int,
    full_ite_path: Path | None = None,
) -> None:
    """Run the Supplementary Fig. S6 pooled-library sensitivity analysis."""

    out_dir.mkdir(parents=True, exist_ok=True)
    adata = ad.read_h5ad(adata_path)
    adata.obs_names_make_unique()
    adata.var_names_make_unique()
    if pool_label not in adata.obs:
        _infer_pool_from_obs_names(adata, pool_label)
    for key in (obs_label, pool_label, celltype_label):
        if key not in adata.obs:
            raise KeyError(f"AnnData.obs does not contain {key!r}.")

    ref = _coerce_label(ref_label)
    expr = _coerce_label(expr_label)
    adata.obs[obs_label] = adata.obs[obs_label].astype(str)
    adata.obs[pool_label] = adata.obs[pool_label].astype(str).astype("category")
    adata.obs[celltype_label] = adata.obs[celltype_label].astype(str).astype("category")
    available_pools = sorted(set(adata.obs[pool_label].astype(str)) - {"unknown"})
    requested_pools = [pool for pool in AD_POOLS if pool in available_pools]
    if len(requested_pools) != len(AD_POOLS):
        raise ValueError(
            "The pooled-library analysis expects these labels: "
            f"{list(AD_POOLS)}; found {available_pools}."
        )

    metadata = {
        "analysis": "Supplementary Methods S5 pooled-library leave-one-out sensitivity",
        "target_gene": target_gene,
        "pool_label": pool_label,
        "celltype_label": celltype_label,
        "pools": requested_pools,
        "latent_dim": latent_dim,
        "epochs": epochs,
        "batch_size": 512,
        "smoothness": smoothness,
        "sinkhorn_tolerance": 1e-9,
        "seed": seed,
        "min_cells_per_pool_celltype": min_cells_per_pool_celltype,
        "min_pools_per_celltype": min_pools_per_celltype,
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    if full_ite_path is not None:
        full_ite = ad.read_h5ad(full_ite_path)
        full_ite.obs[pool_label] = adata.obs[pool_label].reindex(full_ite.obs_names)
        if full_ite.obs[pool_label].isna().any():
            raise ValueError("Full-data ITE cells do not align with AD expression data.")
    else:
        full_ite = _run_candid_adata(
            adata, output_prefix=out_dir / "full_candid", obs_label=obs_label,
            ref_label=ref, expr_label=expr, preweight_label=celltype_label,
            epochs=400, latent_dim=latent_dim, smoothness=0.05, seed=seed, profile="ad",
        )
    full_cells = _gene_effect_table(full_ite, target_gene, pool_label, celltype_label)
    full_pool, full_summary = _summarize_pool_balanced_effects(
        full_cells,
        gene=target_gene,
        min_cells_per_pool_celltype=min_cells_per_pool_celltype,
        min_pools_per_celltype=min_pools_per_celltype,
    )
    full_cells.to_csv(out_dir / f"full_{target_gene.lower()}_cell_level.csv.gz", index=False)
    full_pool.to_csv(out_dir / f"full_pool_celltype_{target_gene.lower()}.csv", index=False)
    full_summary.to_csv(out_dir / f"full_pool_balanced_{target_gene.lower()}_by_celltype.csv", index=False)

    stability_rows = []
    for pool in requested_pools:
        keep = adata.obs[pool_label].astype(str).ne(pool).to_numpy()
        loo_ite = _run_candid_adata(
            adata[keep].copy(),
            output_prefix=out_dir / f"leave_one_{_safe_label(pool)}",
            obs_label=obs_label,
            ref_label=ref,
            expr_label=expr,
            preweight_label=celltype_label,
            epochs=epochs,
            latent_dim=latent_dim,
            smoothness=smoothness,
            seed=seed,
            profile="ad_loo",
        )
        loo_cells = _gene_effect_table(loo_ite, target_gene, pool_label, celltype_label)
        _, loo_summary = _summarize_pool_balanced_effects(
            loo_cells,
            gene=target_gene,
            min_cells_per_pool_celltype=min_cells_per_pool_celltype,
            min_pools_per_celltype=min_pools_per_celltype,
        )
        loo_summary.to_csv(out_dir / f"leave_one_{_safe_label(pool)}_{target_gene.lower()}_summary.csv", index=False)
        merged = full_summary.loc[full_summary["eligible"], ["cell_type", "median_effect"]].merge(
            loo_summary.loc[loo_summary["eligible"], ["cell_type", "median_effect"]],
            on="cell_type",
            suffixes=("_full", "_leave_one"),
        )
        rho, pvalue = (np.nan, np.nan)
        if merged.shape[0] >= 4:
            rho, pvalue = spearmanr(merged["median_effect_full"], merged["median_effect_leave_one"])
        merged["omitted_pool"] = pool
        merged.to_csv(out_dir / f"leave_one_{_safe_label(pool)}_{target_gene.lower()}_profile.csv", index=False)
        stability_rows.append(
            {
                "omitted_pool": pool,
                "n_common_cell_types": int(merged.shape[0]),
                "spearman_rho": float(rho) if np.isfinite(rho) else np.nan,
                "spearman_pvalue": float(pvalue) if np.isfinite(pvalue) else np.nan,
            }
        )
    pd.DataFrame(stability_rows).to_csv(out_dir / f"leave_one_{target_gene.lower()}_stability.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adata", required=True, help="Input Alzheimer .h5ad file.")
    parser.add_argument("--out-dir", required=True, help="Output directory.")
    parser.add_argument("--obs-label", default="condition")
    parser.add_argument("--ref-label", default="Control")
    parser.add_argument("--expr-label", default="Disease")
    parser.add_argument("--preweight-label", default="cell_type")
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--latent-dim", type=int, default=40)
    parser.add_argument("--skip-main-run", action="store_true", help="Skip the default full CANDID run and execute only requested validation routines.")
    parser.add_argument("--run-spp1-pool-loo", action="store_true", help="Run Supplementary Methods S5 / Supplementary Fig. S6 demo.")
    parser.add_argument("--pool-label", default="donor_pool")
    parser.add_argument("--target-gene", default="SPP1")
    parser.add_argument("--loo-epochs", type=int, default=300)
    parser.add_argument("--loo-smoothness", type=float, default=0.05)
    parser.add_argument("--loo-eps", type=float, default=1e-1, help=argparse.SUPPRESS)
    parser.add_argument("--full-ite", type=Path, help="Reuse the full-data Figure 5 ITE in the pooled-library analysis.")
    parser.add_argument("--min-cells-per-pool-celltype", type=int, default=20)
    parser.add_argument("--min-pools-per-celltype", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.skip_main_run:
        run_candid(
            adata_path=Path(args.adata),
            out_dir=Path(args.out_dir),
            obs_label=args.obs_label,
            ref_label=args.ref_label,
            expr_label=args.expr_label,
            preweight_label=args.preweight_label,
            max_epochs=args.epochs,
            latent_dim=args.latent_dim,
            tag="AD",
            profile="ad",
        )
    if args.run_spp1_pool_loo:
        run_spp1_pool_leave_one_out(
            adata_path=Path(args.adata),
            out_dir=Path(args.out_dir) / "spp1_pool_leave_one_out",
            obs_label=args.obs_label,
            ref_label=args.ref_label,
            expr_label=args.expr_label,
            pool_label=args.pool_label,
            celltype_label=args.preweight_label,
            target_gene=args.target_gene,
            epochs=args.loo_epochs,
            latent_dim=args.latent_dim,
            smoothness=args.loo_smoothness,
            eps=args.loo_eps,
            min_cells_per_pool_celltype=args.min_cells_per_pool_celltype,
            min_pools_per_celltype=args.min_pools_per_celltype,
            seed=args.seed,
            full_ite_path=(
                args.full_ite if args.skip_main_run or args.full_ite else
                Path(args.out_dir) / "ite_matrices" / "CANDID_AD_ite.h5ad"
            ),
        )


if __name__ == "__main__":
    main()
