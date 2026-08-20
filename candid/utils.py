"""Shared utilities for CANDID analyses."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse


def to_dense(matrix) -> np.ndarray:
    """Convert dense or sparse array-like input to a NumPy array."""

    return matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)


def read_h5ad(path: str | Path) -> ad.AnnData:
    """Read an AnnData file and make observation/variable names unique."""

    adata = ad.read_h5ad(path)
    adata.obs_names_make_unique()
    adata.var_names_make_unique()
    return adata


def normalize_log1p(
    adata: ad.AnnData,
    *,
    target_sum: float = 1e4,
    copy: bool = True,
) -> ad.AnnData:
    """Library-size normalize and log-transform an AnnData object."""

    result = adata.copy() if copy else adata
    sc.pp.normalize_total(result, target_sum=target_sum)
    sc.pp.log1p(result)
    return result


def require_obs_columns(adata: ad.AnnData, columns: Iterable[str]) -> None:
    """Raise a clear error if required observation columns are missing."""

    missing = [column for column in columns if column not in adata.obs]
    if missing:
        raise KeyError(f"AnnData.obs is missing required columns: {missing}")


def mean_by_group(
    matrix: np.ndarray,
    groups: Iterable[str],
    *,
    index: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Return column means grouped by a categorical label."""

    x = to_dense(matrix)
    labels = pd.Series(list(groups), dtype=str)
    values = []
    names = []
    for group in sorted(labels.unique()):
        mask = labels.eq(group).to_numpy()
        values.append(x[mask].mean(axis=0))
        names.append(group)
    return pd.DataFrame(values, index=names, columns=index)


def save_ite(
    ite: ad.AnnData,
    path: str | Path,
    *,
    method: str = "CANDID",
    source_adata: str | Path | None = None,
) -> Path:
    """Annotate and save an ITE AnnData object."""

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    ite.uns["method"] = method
    if source_adata is not None:
        ite.uns["source_adata"] = str(source_adata)
    ite.write_h5ad(output, compression="gzip")
    return output
