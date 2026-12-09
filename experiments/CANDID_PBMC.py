"""Run CANDID on the Kang IFN-beta-stimulated PBMC dataset.

The optional validation routine implements the donor-paired held-out analysis
described in Methods 2.3.4 and Fig. 6. CANDID is fit only on estimation cells
from split A; donor-matched observed IFN responses are computed from held-out
validation cells in split B.
"""

from __future__ import annotations

import argparse
import json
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

from candid import estimate_treatment_effects, learn_background_space
from CANDID_runner import match_pbmc_heldout, run_candid


CORE_IFN_GENES = (
    "ISG15",
    "IFIT1",
    "IFIT2",
    "IFIT3",
    "IFITM2",
    "IFITM3",
    "OAS1",
    "OASL",
    "IFI6",
    "IFI27",
    "RSAD2",
    "DDX58",
    "HERC5",
    "TRIM22",
)
CANONICAL_IFN_GENES = ("ISG15", "IFIT1", "OAS1")


def _coerce_label(value: str):
    return int(value) if str(value).isdigit() else value


def _to_dense(matrix) -> np.ndarray:
    if sparse.issparse(matrix):
        matrix = matrix.toarray()
    return np.asarray(matrix)


def _gene_matrix(adata: ad.AnnData, genes: list[str], layer: str | None = None) -> np.ndarray:
    missing = [gene for gene in genes if gene not in adata.var_names]
    if missing:
        raise ValueError(f"Required genes are absent from AnnData.var_names: {missing}")
    source = adata.X if layer is None else adata.layers[layer]
    return _to_dense(source[:, adata.var_names.get_indexer(genes)]).astype(float)


def _zscore_columns(frame: pd.DataFrame, gene_columns: list[str]) -> pd.DataFrame:
    result = frame.copy()
    values = result[gene_columns].astype(float)
    centered = values - values.mean(axis=0)
    scale = values.std(axis=0, ddof=0).replace(0, np.nan)
    result[gene_columns] = centered.divide(scale, axis=1).fillna(0.0)
    return result


def _score_ifn_program(frame: pd.DataFrame, gene_columns: list[str]) -> pd.DataFrame:
    result = frame.copy()
    result["ifn_magnitude_score"] = result[gene_columns].mean(axis=1)
    result["ifn_directionality_score"] = (result[gene_columns] > 0).mean(axis=1)
    return result


def make_stratified_splits(
    adata: ad.AnnData,
    *,
    donor_label: str,
    obs_label: str,
    celltype_label: str,
    n_splits: int = 10,
    validation_fraction: float = 0.5,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split cells within each donor x condition x cell-type stratum."""

    for key in (donor_label, obs_label, celltype_label):
        if key not in adata.obs:
            raise KeyError(f"AnnData.obs does not contain {key!r}.")
    rng = np.random.default_rng(seed)
    groups = adata.obs.groupby([donor_label, obs_label, celltype_label], observed=True).indices
    splits = []
    for _ in range(n_splits):
        estimation = []
        validation = []
        for indices in groups.values():
            idx = np.asarray(indices, dtype=int).copy()
            rng.shuffle(idx)
            if idx.size < 2:
                estimation.extend(idx.tolist())
                continue
            n_validation = int(round(idx.size * validation_fraction))
            n_validation = min(max(n_validation, 1), idx.size - 1)
            validation.extend(idx[:n_validation].tolist())
            estimation.extend(idx[n_validation:].tolist())
        splits.append((np.asarray(estimation, dtype=int), np.asarray(validation, dtype=int)))
    return splits


def _observed_validation_response(
    adata: ad.AnnData,
    validation_idx: np.ndarray,
    *,
    genes: list[str],
    donor_label: str,
    obs_label: str,
    celltype_label: str,
    ref_label: str,
    expr_label: str,
    layer: str | None,
    min_cells_per_stratum: int,
) -> pd.DataFrame:
    val = adata[validation_idx].copy()
    x = _gene_matrix(val, genes, layer=layer)
    obs = val.obs[[donor_label, obs_label, celltype_label]].copy()
    obs.columns = ["donor", "condition", "cell_type"]
    rows = []
    for (donor, cell_type), sub in obs.groupby(["donor", "cell_type"], observed=True):
        stim_idx = sub.index[sub["condition"].astype(str).eq(str(expr_label))]
        ctrl_idx = sub.index[sub["condition"].astype(str).eq(str(ref_label))]
        if len(stim_idx) < min_cells_per_stratum or len(ctrl_idx) < min_cells_per_stratum:
            continue
        stim_pos = val.obs_names.get_indexer(stim_idx)
        ctrl_pos = val.obs_names.get_indexer(ctrl_idx)
        diff = x[stim_pos].mean(axis=0) - x[ctrl_pos].mean(axis=0)
        rows.append({"donor": donor, "cell_type": cell_type, **dict(zip(genes, diff))})
    if not rows:
        return pd.DataFrame(columns=["donor", "cell_type", *genes])
    return pd.DataFrame(rows)


def _candid_split_response(
    ite: ad.AnnData,
    *,
    genes: list[str],
    donor_label: str,
    celltype_label: str,
    min_cells_per_stratum: int,
) -> pd.DataFrame:
    x = _gene_matrix(ite, genes)
    obs = ite.obs[[donor_label, celltype_label]].copy()
    obs.columns = ["donor", "cell_type"]
    rows = []
    for (donor, cell_type), sub in obs.groupby(["donor", "cell_type"], observed=True):
        if sub.shape[0] < min_cells_per_stratum:
            continue
        pos = ite.obs_names.get_indexer(sub.index)
        effect = np.median(x[pos], axis=0)
        rows.append({"donor": donor, "cell_type": cell_type, **dict(zip(genes, effect))})
    if not rows:
        return pd.DataFrame(columns=["donor", "cell_type", *genes])
    return pd.DataFrame(rows)


def _bootstrap_spearman(
    table: pd.DataFrame,
    *,
    x_col: str,
    y_col: str,
    donor_col: str = "donor",
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    clean = table[[donor_col, x_col, y_col]].dropna()
    if clean.shape[0] < 4:
        return np.nan, np.nan, np.nan
    rho = float(spearmanr(clean[x_col], clean[y_col]).statistic)
    donors = clean[donor_col].astype(str).unique()
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_bootstrap):
        sampled = rng.choice(donors, size=len(donors), replace=True)
        sampled_table = pd.concat(
            [clean.loc[clean[donor_col].astype(str).eq(donor)] for donor in sampled],
            ignore_index=True,
        )
        if sampled_table[x_col].nunique() > 1 and sampled_table[y_col].nunique() > 1:
            boot.append(float(spearmanr(sampled_table[x_col], sampled_table[y_col]).statistic))
    if not boot:
        return rho, np.nan, np.nan
    return rho, float(np.nanpercentile(boot, 2.5)), float(np.nanpercentile(boot, 97.5))


def _run_candid_subset(
    adata: ad.AnnData,
    estimation_idx: np.ndarray,
    *,
    output_prefix: Path,
    obs_label: str,
    ref_label,
    expr_label,
    preweight_label: str | None,
    epochs: int,
    latent_dim: int,
    smoothness: float,
    eps: float,
    seed: int,
) -> ad.AnnData:
    cf_path = output_prefix.with_name(output_prefix.name + "_cf.npy")
    ite_path = output_prefix.with_name(output_prefix.name + "_ite.h5ad")
    if cf_path.exists() and ite_path.exists():
        return ad.read_h5ad(ite_path)
    subset = adata[estimation_idx].copy()
    cf, _ = learn_background_space(
        adata=subset,
        obs_label=obs_label,
        ref_label=ref_label,
        expr_label=expr_label,
        output_path=cf_path,
        covariate_keys=[],
        batch_key=None,
        scale_input=True,
        latent_dim=latent_dim,
        max_epochs=epochs,
        batch_size=512,
        seed=seed,
    )
    _, _, ite, _ = estimate_treatment_effects(
        adata=subset,
        cf_matrix=cf,
        obs_label=obs_label,
        ref_label=ref_label,
        expr_label=expr_label,
        smoothness=smoothness,
        eps=eps,
        preweight_label=preweight_label,
        expression_transform="log1p_scale",
    )
    ite.write_h5ad(ite_path, compression="gzip")
    return ite


def run_ifn_donor_paired_validation(
    *,
    adata_path: Path,
    out_dir: Path,
    obs_label: str,
    ref_label: str,
    expr_label: str,
    donor_label: str,
    celltype_label: str,
    epochs: int,
    latent_dim: int,
    smoothness: float,
    eps: float,
    n_splits: int,
    validation_fraction: float,
    min_cells_per_stratum: int,
    expression_layer: str | None,
    n_bootstrap: int,
    seed: int,
) -> None:
    """Run the Fig. 6 donor-paired IFN validation workflow."""

    out_dir.mkdir(parents=True, exist_ok=True)
    adata = ad.read_h5ad(adata_path)
    adata.obs_names_make_unique()
    adata.var_names_make_unique()
    for key in (obs_label, donor_label, celltype_label):
        if key not in adata.obs:
            raise KeyError(f"AnnData.obs does not contain {key!r}.")
        adata.obs[key] = adata.obs[key].astype(str).astype("category")

    genes = [gene for gene in CORE_IFN_GENES if gene in adata.var_names]
    if len(genes) < 4:
        raise ValueError("Fewer than four predefined core IFN genes are present.")
    canonical = [gene for gene in CANONICAL_IFN_GENES if gene in genes]
    ref = _coerce_label(ref_label)
    expr = _coerce_label(expr_label)

    metadata = {
        "analysis": "Methods 2.3.4 / Fig. 6 donor-paired IFN validation",
        "core_ifn_genes": genes,
        "canonical_ifn_genes": canonical,
        "n_splits": n_splits,
        "validation_fraction": validation_fraction,
        "min_cells_per_stratum": min_cells_per_stratum,
        "latent_dim": latent_dim,
        "epochs": epochs,
        "smoothness": smoothness,
        "sinkhorn_epsilon": eps,
        "seed": seed,
        "n_bootstrap": n_bootstrap,
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    splits = make_stratified_splits(
        adata,
        donor_label=donor_label,
        obs_label=obs_label,
        celltype_label=celltype_label,
        n_splits=n_splits,
        validation_fraction=validation_fraction,
        seed=seed,
    )

    pair_rows = []
    gene_rows = []
    for split_id, (estimation_idx, validation_idx) in enumerate(splits, start=1):
        ite = _run_candid_subset(
            adata,
            estimation_idx,
            output_prefix=out_dir / f"split_{split_id:02d}",
            obs_label=obs_label,
            ref_label=ref,
            expr_label=expr,
            preweight_label=celltype_label,
            epochs=epochs,
            latent_dim=latent_dim,
            smoothness=smoothness,
            eps=eps,
            seed=seed,
        )
        observed = _observed_validation_response(
            adata,
            validation_idx,
            genes=genes,
            donor_label=donor_label,
            obs_label=obs_label,
            celltype_label=celltype_label,
            ref_label=ref_label,
            expr_label=expr_label,
            layer=expression_layer,
            min_cells_per_stratum=min_cells_per_stratum,
        )
        candid = _candid_split_response(
            ite,
            genes=genes,
            donor_label=donor_label,
            celltype_label=celltype_label,
            min_cells_per_stratum=min_cells_per_stratum,
        )
        observed = _score_ifn_program(_zscore_columns(observed, genes), genes)
        candid = _score_ifn_program(_zscore_columns(candid, genes), genes)
        merged = observed.merge(candid, on=["donor", "cell_type"], suffixes=("_observed", "_candid"))
        merged["split"] = split_id
        pair_rows.append(
            merged[
                [
                    "split",
                    "donor",
                    "cell_type",
                    "ifn_magnitude_score_observed",
                    "ifn_magnitude_score_candid",
                    "ifn_directionality_score_observed",
                    "ifn_directionality_score_candid",
                ]
            ]
        )
        for gene in canonical:
            gene_rows.append(
                merged[["split", "donor", "cell_type", f"{gene}_observed", f"{gene}_candid"]]
                .rename(columns={f"{gene}_observed": "observed", f"{gene}_candid": "candid"})
                .assign(gene=gene)
            )

    pair_table = pd.concat(pair_rows, ignore_index=True) if pair_rows else pd.DataFrame()
    gene_table = pd.concat(gene_rows, ignore_index=True) if gene_rows else pd.DataFrame()
    pair_table.to_csv(out_dir / "ifn_donor_celltype_split_scores.csv", index=False)
    gene_table.to_csv(out_dir / "canonical_ifn_gene_split_scores.csv", index=False)

    pair_score_columns = [
        "ifn_magnitude_score_observed",
        "ifn_magnitude_score_candid",
        "ifn_directionality_score_observed",
        "ifn_directionality_score_candid",
    ]
    if not pair_table.empty:
        pair_summary = (
            pair_table.groupby(["donor", "cell_type"], observed=True)[pair_score_columns]
            .agg(["median", lambda x: x.quantile(0.25), lambda x: x.quantile(0.75)])
            .reset_index()
        )
        pair_summary.columns = [
            "_".join([part for part in col if part]).replace("<lambda_0>", "q1").replace("<lambda_1>", "q3")
            for col in pair_summary.columns.to_flat_index()
        ]
        pair_summary.to_csv(out_dir / "ifn_donor_celltype_median_scores.csv", index=False)
    else:
        pd.DataFrame().to_csv(out_dir / "ifn_donor_celltype_median_scores.csv", index=False)

    if not gene_table.empty:
        gene_summary = (
            gene_table.groupby(["gene", "donor", "cell_type"], observed=True)[["observed", "candid"]]
            .agg(["median", lambda x: x.quantile(0.25), lambda x: x.quantile(0.75)])
            .reset_index()
        )
        gene_summary.columns = [
            "_".join([part for part in col if part]).replace("<lambda_0>", "q1").replace("<lambda_1>", "q3")
            for col in gene_summary.columns.to_flat_index()
        ]
        gene_summary.to_csv(out_dir / "canonical_ifn_gene_median_scores.csv", index=False)
    else:
        pd.DataFrame().to_csv(out_dir / "canonical_ifn_gene_median_scores.csv", index=False)

    split_metrics = []
    if not pair_table.empty:
        for split_id, sub in pair_table.groupby("split", observed=True):
            for score in ("magnitude", "directionality"):
                rho, lo, hi = _bootstrap_spearman(
                    sub,
                    x_col=f"ifn_{score}_score_observed",
                    y_col=f"ifn_{score}_score_candid",
                    n_bootstrap=n_bootstrap,
                    seed=seed + int(split_id),
                )
                split_metrics.append(
                    {
                        "split": split_id,
                        "endpoint": f"IFN_{score}",
                        "spearman_rho": rho,
                        "ci_low": lo,
                        "ci_high": hi,
                    }
                )
    if not gene_table.empty:
        for (split_id, gene), sub in gene_table.groupby(["split", "gene"], observed=True):
            rho, lo, hi = _bootstrap_spearman(
                sub,
                x_col="observed",
                y_col="candid",
                n_bootstrap=n_bootstrap,
                seed=seed + int(split_id),
            )
            sign = float(np.mean(np.sign(sub["observed"]) == np.sign(sub["candid"]))) if not sub.empty else np.nan
            split_metrics.append(
                {
                    "split": split_id,
                    "endpoint": gene,
                    "spearman_rho": rho,
                    "ci_low": lo,
                    "ci_high": hi,
                    "sign_concordance": sign,
                }
            )
    split_metrics = pd.DataFrame(split_metrics)
    if "sign_concordance" not in split_metrics.columns:
        split_metrics["sign_concordance"] = np.nan
    split_metrics.to_csv(out_dir / "ifn_validation_split_metrics.csv", index=False)
    if not split_metrics.empty:
        endpoint_summary = (
            split_metrics.groupby("endpoint", observed=True)
            .agg(
                median_spearman_rho=("spearman_rho", "median"),
                q1_spearman_rho=("spearman_rho", lambda x: x.quantile(0.25)),
                q3_spearman_rho=("spearman_rho", lambda x: x.quantile(0.75)),
                median_sign_concordance=("sign_concordance", "median"),
            )
            .reset_index()
        )
        endpoint_summary.to_csv(out_dir / "ifn_validation_endpoint_summary.csv", index=False)
    else:
        pd.DataFrame().to_csv(out_dir / "ifn_validation_endpoint_summary.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adata", required=True, help="Input Kang PBMC .h5ad file.")
    parser.add_argument("--out-dir", required=True, help="Output directory.")
    parser.add_argument("--obs-label", default="condition")
    parser.add_argument("--ref-label", default="ctrl")
    parser.add_argument("--expr-label", default="stimulated")
    parser.add_argument("--preweight-label", default=None)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--latent-dim", type=int)
    parser.add_argument("--skip-main-run", action="store_true", help="Skip the default full CANDID run and execute only requested validation routines.")
    parser.add_argument("--run-ifn-validation", action="store_true", help="Run the earlier donor-paired validation demo.")
    parser.add_argument("--donor-label", default="donor")
    parser.add_argument("--validation-epochs", type=int, default=400)
    parser.add_argument("--validation-splits", type=int, default=10)
    parser.add_argument("--validation-fraction", type=float, default=0.5)
    parser.add_argument("--validation-smoothness", type=float, default=1e-4)
    parser.add_argument("--validation-eps", type=float, default=1e-1)
    parser.add_argument("--validation-layer", default=None)
    parser.add_argument("--min-cells-per-stratum", type=int, default=2)
    parser.add_argument("--bootstrap-iterations", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--heldout-b", type=Path,
        help="For the Figure 6 core, read estimation A via --adata and held-out B here.",
    )
    args = parser.parse_args()

    if args.heldout_b is not None:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        transport, effect = match_pbmc_heldout(
            ad.read_h5ad(args.adata), ad.read_h5ad(args.heldout_b),
            output_path=out_dir / "CANDID_PBMC_A_cf.npy", seed=args.seed,
            max_epochs=args.epochs,
        )
        np.save(out_dir / "CANDID_PBMC_B_to_A_transport.npy", transport)
        effect.write_h5ad(out_dir / "CANDID_PBMC_B_ite.h5ad", compression="gzip")
        return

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
            tag="PBMC",
            profile="pbmc_pooled",
        )
    if args.run_ifn_validation:
        run_ifn_donor_paired_validation(
            adata_path=Path(args.adata),
            out_dir=Path(args.out_dir) / "ifn_donor_paired_validation",
            obs_label=args.obs_label,
            ref_label=args.ref_label,
            expr_label=args.expr_label,
            donor_label=args.donor_label,
            celltype_label=args.preweight_label or "cell_type",
            epochs=args.validation_epochs,
            latent_dim=args.latent_dim if args.latent_dim is not None else 40,
            smoothness=args.validation_smoothness,
            eps=args.validation_eps,
            n_splits=args.validation_splits,
            validation_fraction=args.validation_fraction,
            min_cells_per_stratum=args.min_cells_per_stratum,
            expression_layer=args.validation_layer,
            n_bootstrap=args.bootstrap_iterations,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
