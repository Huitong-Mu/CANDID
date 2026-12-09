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
    parser.add_argument("--run-ifn-validation", action="store_true", help="Run the Figure 6 strict A/B validation.")
    parser.add_argument("--donor-label", default="donor")
    parser.add_argument("--validation-epochs", type=int, default=20)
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
        from argparse import Namespace
        from pbmc_validation import run
        run(Namespace(
            adata=Path(args.adata),
            output_dir=Path(args.out_dir) / "ifn_donor_paired_validation",
            n_splits=args.validation_splits,
            max_epochs=args.validation_epochs, batch_size=1024,
        ))



if __name__ == "__main__":
    main()
