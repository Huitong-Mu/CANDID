#!/usr/bin/env python
"""Convert CellOT transported expression to the common truth-evaluation ITE."""

import argparse
from pathlib import Path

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
    parser.add_argument("--predicted", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--iterations", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data = ad.read_h5ad(args.adata)
    control_mask = data.obs["Groups"].astype(str).eq("1").to_numpy()
    control = lognorm(data.X[control_mask])
    predicted = np.asarray(np.load(args.predicted), dtype=np.float32)
    if predicted.shape != control.shape:
        raise ValueError(f"CellOT prediction {predicted.shape} != controls {control.shape}")
    result = ad.AnnData(
        X=(predicted - control).astype(np.float32),
        obs=data.obs.loc[control_mask].copy(),
        var=data.var.copy(),
    )
    result.obs_names = data.obs_names[control_mask]
    result.uns["method"] = "CellOT"
    result.uns["ITE_definition"] = "transported treated expression - observed control expression"
    result.uns["evaluation_scale"] = "log1p_normalize_total_1e4"
    result.uns["run_parameters"] = {"iterations": int(args.iterations), "seed": int(args.seed)}
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    result.write_h5ad(output, compression="gzip")
    print(f"saved {output}")


if __name__ == "__main__":
    main()
