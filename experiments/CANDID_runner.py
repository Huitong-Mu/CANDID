"""Shared CANDID experiment runner used by the dataset-specific scripts."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("OMP_MAX_ACTIVE_LEVELS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

import anndata as ad
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from candid import estimate_treatment_effects, learn_background_space


def _coerce_label(value: str):
    return int(value) if str(value).isdigit() else value


def run_candid(
    *,
    adata_path: Path,
    out_dir: Path,
    obs_label: str,
    ref_label: str,
    expr_label: str,
    preweight_label: str | None,
    max_epochs: int,
    latent_dim: int,
    tag: str,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cf_dir = out_dir / "cf_matrices"
    ite_dir = out_dir / "ite_matrices"
    cf_dir.mkdir(exist_ok=True)
    ite_dir.mkdir(exist_ok=True)

    adata = ad.read_h5ad(adata_path)
    adata.obs_names_make_unique()
    adata.var_names_make_unique()

    ref = _coerce_label(ref_label)
    expr = _coerce_label(expr_label)
    preweight = preweight_label if preweight_label and preweight_label in adata.obs else None

    cf, _ = learn_background_space(
        adata=adata,
        obs_label=obs_label,
        ref_label=ref,
        expr_label=expr,
        output_path=cf_dir / f"CANDID_{tag}_cf.npy",
        covariate_keys=[],
        batch_key=None,
        scale_input=True,
        latent_dim=latent_dim,
        max_epochs=max_epochs,
        batch_size=512,
        seed=42,
    )

    cf, transport, te, _ = estimate_treatment_effects(
        adata=adata,
        cf_matrix=cf,
        obs_label=obs_label,
        ref_label=ref,
        expr_label=expr,
        smoothness=1e-4,
        eps=1e-1,
        preweight_label=preweight,
        expression_transform="log1p_scale",
        ari_rep_n_pcs=15,
    )

    te.uns["method"] = "CANDID"
    te.uns["source_adata"] = str(adata_path)
    te.uns["candid_epochs"] = int(max_epochs)
    te.uns["candid_call"] = "learn_background_space + estimate_treatment_effects"

    np.save(cf_dir / f"CANDID_{tag}_cf.npy", np.asarray(cf, dtype=np.float32))
    np.save(out_dir / f"CANDID_{tag}_transport.npy", np.asarray(transport, dtype=np.float32))
    te.write_h5ad(ite_dir / f"CANDID_{tag}_ite.h5ad", compression="gzip")
