#!/usr/bin/env python
"""Train contrastiveVI and export decoded salient-minus-background ITE."""

import argparse
import os
import random
from pathlib import Path

os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
os.environ.setdefault("NUMBA_CACHE_DIR", "/private/tmp/contrastivevi-numba-cache")
os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/contrastivevi-mpl-cache")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "True")
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_key, "1")

import anndata as ad
import numpy as np
import scvi
import torch
from scvi.external import ContrastiveVI


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adata", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    scvi.settings.seed = args.seed

    source_path = Path(args.adata).resolve()
    tag = source_path.stem
    output = Path(args.out_dir).resolve() / "contrastiveVI" / f"{tag}_ite.h5ad"
    model_dir = output.parent / f"{tag}_model"
    if output.exists() and not args.force:
        print(f"skip existing {tag}")
        return

    data = ad.read_h5ad(source_path)
    data.obs_names_make_unique()
    data.var_names_make_unique()
    condition = data.obs["Groups"].astype(str)
    background_indices = np.flatnonzero(condition.eq("1").to_numpy())
    target_indices = np.flatnonzero(condition.eq("2").to_numpy())
    ContrastiveVI.setup_anndata(data)
    model = ContrastiveVI(
        data,
        n_background_latent=10,
        n_salient_latent=10,
        use_observed_lib_size=False,
    )
    model.train(
        background_indices=background_indices,
        target_indices=target_indices,
        max_epochs=args.epochs,
        early_stopping=True,
    )

    decoded = model.get_normalized_expression(
        adata=data,
        indices=target_indices,
        library_size=1e4,
        return_numpy=True,
    )
    background = np.asarray(decoded["background"], dtype=np.float32)
    salient = np.asarray(decoded["salient"], dtype=np.float32)
    matrix = np.log1p(salient) - np.log1p(background)
    result = ad.AnnData(
        X=matrix.astype(np.float32),
        obs=data.obs.iloc[target_indices].copy(),
        var=data.var.copy(),
    )
    result.obs_names = data.obs_names[target_indices]
    result.uns["method"] = "contrastiveVI"
    result.uns["ITE_definition"] = "log1p(decoded salient at 1e4) - log1p(decoded background at 1e4)"
    result.uns["evaluation_scale"] = "log1p_normalize_total_1e4"
    result.uns["run_parameters"] = {"epochs": int(args.epochs), "seed": int(args.seed)}
    output.parent.mkdir(parents=True, exist_ok=True)
    result.write_h5ad(output, compression="gzip")
    model.save(str(model_dir), overwrite=True)
    print(f"saved contrastiveVI for {tag}")


if __name__ == "__main__":
    main()
