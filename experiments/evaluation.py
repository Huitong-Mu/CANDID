"""Evaluation utilities for CANDID and baseline outputs."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler

try:
    import scib
except ImportError:  # pragma: no cover - optional benchmark dependency.
    scib = None


def to_dense(matrix) -> np.ndarray:
    return matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)


def clean_adata(adata: ad.AnnData, categorical_keys: Iterable[str]) -> ad.AnnData:
    """Make names unique and cast selected obs columns to categorical strings."""

    adata = adata.copy()
    adata.obs_names_make_unique()
    adata.var_names_make_unique()
    for key in categorical_keys:
        if key in adata.obs:
            adata.obs[key] = adata.obs[key].astype(str).astype("category")
    return adata


def build_eval_representation(
    matrix: np.ndarray,
    *,
    max_pcs: int = 50,
    random_state: int = 42,
) -> np.ndarray:
    """Scale a matrix and optionally reduce it by PCA for clustering metrics."""

    x = np.nan_to_num(to_dense(matrix).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    x = StandardScaler().fit_transform(x)
    n_components = min(max_pcs, x.shape[0] - 1, x.shape[1] - 1)
    if n_components >= 2 and x.shape[1] > max_pcs:
        x = PCA(n_components=n_components, random_state=random_state).fit_transform(x)
        x = StandardScaler().fit_transform(x)
    return np.asarray(x, dtype=np.float32)


def evaluate_cf_representation(
    cf_matrix: np.ndarray,
    adata: ad.AnnData,
    *,
    condition_key: str,
    label_key: str,
    n_neighbors: int = 15,
    random_state: int = 42,
) -> pd.Series:
    """Evaluate CF disentanglement with ASW and adjusted PCR.

    Higher values indicate better cell-state preservation (ASW) and weaker
    residual condition-associated variation (PCR score as reported by scIB).
    """

    if scib is None:
        raise ImportError("scib is required for CF ASW/PCR evaluation.")
    eval_adata = clean_adata(adata, [condition_key, label_key])
    rep = build_eval_representation(cf_matrix, random_state=random_state)
    rep_adata = ad.AnnData(X=rep, obs=eval_adata.obs.copy())
    rep_adata.obsm["X_eval"] = rep
    sc.pp.neighbors(
        rep_adata,
        n_neighbors=min(n_neighbors, rep_adata.n_obs - 1),
        use_rep="X_eval",
        random_state=random_state,
    )
    metrics = scib.metrics.metrics(
        adata=eval_adata,
        adata_int=rep_adata,
        batch_key=condition_key,
        label_key=label_key,
        embed="X_eval",
        isolated_labels_asw_=True,
        graph_conn_=False,
        silhouette_=True,
        nmi_=False,
        ari_=False,
        pcr_=True,
    )
    series = metrics.iloc[:, 0] if isinstance(metrics, pd.DataFrame) else metrics
    out = {}
    for key, value in series.items():
        lower = str(key).lower()
        if "asw" in lower and "label" in lower:
            out["ASW"] = float(value)
        if "pcr" in lower:
            out["PCR"] = float(value)
    return pd.Series(out)


def best_kmeans_ari_nmi(
    representation: np.ndarray,
    labels: Iterable[str],
    *,
    k_range: Iterable[int] | None = None,
    random_state: int = 42,
) -> pd.Series:
    """Cluster an ITE representation and return the best ARI/NMI pair."""

    labels = pd.Series(list(labels), dtype="object").fillna("missing").astype(str).to_numpy()
    if len(set(labels)) < 2:
        return pd.Series({"ARI": np.nan, "NMI": np.nan, "best_k": np.nan})
    rep = build_eval_representation(representation, max_pcs=15, random_state=random_state)
    if k_range is None:
        k_range = range(2, min(9, rep.shape[0]))
    best = {"ARI": -np.inf, "NMI": np.nan, "best_k": np.nan}
    for k in k_range:
        if k < 2 or k >= rep.shape[0]:
            continue
        clusters = KMeans(n_clusters=int(k), n_init=30, random_state=random_state).fit_predict(rep)
        ari = adjusted_rand_score(labels, clusters)
        nmi = normalized_mutual_info_score(labels, clusters)
        if ari > best["ARI"]:
            best = {"ARI": float(ari), "NMI": float(nmi), "best_k": int(k)}
    return pd.Series(best)


def align_ite_obs_names(
    ite: ad.AnnData,
    adata: ad.AnnData,
    *,
    condition_key: str,
    perturbed_label: str,
) -> pd.Index:
    """Align ITE rows to the corresponding perturbed cells in the source data."""

    ite_names = pd.Index(ite.obs_names.astype(str))
    adata_names = pd.Index(adata.obs_names.astype(str))
    if len(ite_names.difference(adata_names)) == 0:
        return ite.obs_names
    mask = adata.obs[condition_key].astype(str).eq(str(perturbed_label)).to_numpy()
    if int(mask.sum()) == ite.n_obs:
        return adata.obs_names[mask]
    raise ValueError("Cannot align ITE rows to source AnnData observations.")


def evaluate_ite_file(
    ite_path: str | Path,
    adata_path: str | Path,
    *,
    condition_key: str,
    perturbed_label: str,
    response_key: str,
) -> pd.Series:
    """Evaluate one ITE AnnData file against response-state labels."""

    adata = clean_adata(ad.read_h5ad(adata_path), [condition_key, response_key])
    ite = ad.read_h5ad(ite_path)
    obs_names = align_ite_obs_names(
        ite,
        adata,
        condition_key=condition_key,
        perturbed_label=perturbed_label,
    )
    rep = ite.obsm["X_ari"] if "X_ari" in ite.obsm else ite.X
    labels = adata[obs_names].obs[response_key].astype(str).to_numpy()
    return best_kmeans_ari_nmi(rep, labels)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate one CANDID ITE file.")
    parser.add_argument("--ite", required=True)
    parser.add_argument("--adata", required=True)
    parser.add_argument("--condition-key", default="Groups")
    parser.add_argument("--perturbed-label", default="2")
    parser.add_argument("--response-key", default="Response_state")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    result = evaluate_ite_file(
        args.ite,
        args.adata,
        condition_key=args.condition_key,
        perturbed_label=args.perturbed_label,
        response_key=args.response_key,
    )
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        result.to_frame("score").to_csv(args.out)
    else:
        print(result.to_string())


if __name__ == "__main__":
    main()
