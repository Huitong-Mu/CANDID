#!/usr/bin/env python
"""Train official CANDID once and export CANDID and CPA cell-level ITEs."""

import argparse
import json
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
os.environ.setdefault("NUMBA_CACHE_DIR", "/private/tmp/candid-numba-cache")
os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/candid-mpl-cache")
os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "True")
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_key, "1")

import anndata as ad
import numpy as np
import torch
from scipy import sparse


def dense(x):
    return x.toarray() if sparse.issparse(x) else np.asarray(x)


def lognorm(x, target_sum=1e4):
    x = dense(x).astype(np.float32, copy=False)
    totals = x.sum(axis=1, keepdims=True)
    totals[totals <= 0] = 1.0
    return np.log1p(x / totals * target_sum).astype(np.float32)


def extract_prediction(model, query):
    """Handle CPA 0.8.x prediction APIs used by the existing environment."""

    result = model.predict(adata=query)
    if "CPA_pred" in query.obsm:
        return np.asarray(query.obsm["CPA_pred"], dtype=np.float32)
    if isinstance(result, ad.AnnData):
        if "CPA_pred" in result.obsm:
            return np.asarray(result.obsm["CPA_pred"], dtype=np.float32)
        return dense(result.X).astype(np.float32)
    if isinstance(result, dict):
        for key in ("CPA_pred", "prediction", "mean"):
            if key in result:
                return dense(result[key]).astype(np.float32)
    if result is not None:
        arr = dense(result)
        if arr.ndim == 2:
            return arr.astype(np.float32)
    raise RuntimeError("Could not extract CPA prediction from model.predict().")


def save_ite(matrix, source, mask, output, method, metadata):
    result = ad.AnnData(
        X=np.asarray(matrix, dtype=np.float32),
        obs=source.obs.loc[mask].copy(),
        var=source.var.copy(),
    )
    result.obs_names = source.obs_names[mask]
    result.uns["method"] = method
    result.uns["evaluation_scale"] = "log1p_normalize_total_1e4"
    result.uns["run_parameters"] = metadata
    output.parent.mkdir(parents=True, exist_ok=True)
    result.write_h5ad(output, compression="gzip")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adata", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--latent-dim", type=int, default=40)
    parser.add_argument("--smoothness", type=float, default=1e-4)
    parser.add_argument("--epsilon", type=float, default=1e-1)
    parser.add_argument("--hard-cell-state-match", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    repo_root = Path(args.repo_root).resolve()
    sys.path.insert(0, str(repo_root))
    from candid.model import estimate_treatment_effects, learn_background_space

    source_path = Path(args.adata).resolve()
    tag = source_path.stem
    out_dir = Path(args.out_dir).resolve()
    candid_path = out_dir / "CANDID" / f"{tag}_ite.h5ad"
    cpa_path = out_dir / "CPA" / f"{tag}_ite.h5ad"
    if not args.force and candid_path.exists() and cpa_path.exists():
        print(f"skip existing {tag}", flush=True)
        return

    raw = ad.read_h5ad(source_path)
    raw.obs_names_make_unique()
    raw.var_names_make_unique()
    raw.obs["Groups"] = raw.obs["Groups"].astype(str)
    raw.obs["group"] = raw.obs["group"].astype(str).astype("category")

    data = raw.copy()
    data.X = lognorm(raw.X)
    latent_path = out_dir / "CANDID" / f"{tag}_background.npy"
    latent_path.parent.mkdir(parents=True, exist_ok=True)
    latent, model = learn_background_space(
        data,
        obs_label="Groups",
        ref_label="1",
        expr_label="2",
        output_path=latent_path,
        scale_input=False,
        latent_dim=args.latent_dim,
        max_epochs=args.epochs,
        batch_size=512,
        seed=args.seed,
    )

    _, transport, candid_ite, candid_matrix = estimate_treatment_effects(
        data,
        latent,
        obs_label="Groups",
        ref_label="1",
        expr_label="2",
        smoothness=args.smoothness,
        eps=args.epsilon,
        preweight_label="group",
        enforce_preweight_match=args.hard_cell_state_match,
        expression_transform="raw",
    )
    treated_mask = data.obs["Groups"].astype(str).eq("2").to_numpy()
    metadata = {
        "epochs": int(args.epochs),
        "latent_dim": int(args.latent_dim),
        "smoothness": float(args.smoothness),
        "epsilon": float(args.epsilon),
        "preweight_label": "group",
        "hard_cell_state_match": bool(args.hard_cell_state_match),
        "seed": int(args.seed),
        "official_repo": "https://github.com/Huitong-Mu/CANDID",
    }
    save_ite(candid_matrix, data, treated_mask, candid_path, "CANDID", metadata)
    np.save(out_dir / "CANDID" / f"{tag}_transport.npy", np.asarray(transport, dtype=np.float32))

    # CPA direct counterfactual: relabel the same treated cells as control and
    # decode them with the trained compositional perturbation model.
    model_data = model.adata
    model_groups = model_data.obs["Groups"].astype(str)
    query = model_data[model_groups.eq("2").to_numpy()].copy()
    query.obs["Groups"] = "1"
    if "model_condition" in query.obs:
        query.obs["model_condition"] = "control"
    predicted_control = extract_prediction(model, query)
    observed_treated = dense(data.X[treated_mask]).astype(np.float32)
    cpa_matrix = observed_treated - predicted_control[:, : observed_treated.shape[1]]
    save_ite(cpa_matrix, data, treated_mask, cpa_path, "CPA", metadata)

    with (out_dir / "CANDID" / f"{tag}_run.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)
    print(f"saved CANDID and CPA for {tag}", flush=True)


if __name__ == "__main__":
    main()
