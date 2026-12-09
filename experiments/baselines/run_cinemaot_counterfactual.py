#!/usr/bin/env python
"""Run the official CANDID-repository CINEMA-OT baseline."""

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
os.environ.setdefault("NUMBA_CACHE_DIR", "/private/tmp/cinema-numba-cache")
os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/cinema-mpl-cache")

import anndata as ad
import numpy as np
from scipy import sparse


def dense(x):
    return x.toarray() if sparse.issparse(x) else np.asarray(x)


def lognorm(x):
    x = dense(x).astype(np.float32, copy=False)
    totals = x.sum(axis=1, keepdims=True)
    totals[totals <= 0] = 1.0
    return np.log1p(x / totals * 1e4).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adata", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    sys.path.insert(0, str(Path(args.repo_root).resolve()))
    from experiments.baselines.CINEMA_OT import cinema_ot

    source_path = Path(args.adata).resolve()
    tag = source_path.stem
    output = Path(args.out_dir).resolve() / "CINEMA-OT" / f"{tag}_ite.h5ad"
    if output.exists() and not args.force:
        print(f"skip existing {tag}")
        return

    data = ad.read_h5ad(source_path)
    data.obs_names_make_unique()
    data.var_names_make_unique()
    data.X = lognorm(data.X)
    _, transport, ite = cinema_ot(
        data,
        condition_key="Groups",
        control_label="1",
        perturbed_label="2",
        n_components=20,
        preweight_key="group",
    )
    ite.uns["evaluation_scale"] = "log1p_normalize_total_1e4"
    ite.uns["run_parameters"] = {
        "n_components": 20,
        "preweight_key": "group",
        "official_repo": "https://github.com/Huitong-Mu/CANDID",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    ite.write_h5ad(output, compression="gzip")
    np.save(output.parent / f"{tag}_transport.npy", np.asarray(transport, dtype=np.float32))
    print(f"saved CINEMA-OT for {tag}")


if __name__ == "__main__":
    main()
