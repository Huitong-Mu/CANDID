"""Evaluation utilities for CANDID and baseline outputs."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Mapping

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler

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

    import scanpy as sc

    try:
        import scib
    except ImportError as exc:
        raise ImportError("scib is required for CF ASW/PCR evaluation.") from exc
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


def fixed_kmeans_ari_nmi(matrix: np.ndarray, labels: Iterable[str]) -> pd.Series:
    """Score the Figure 4A/B clustering of raw ITE features."""
    matrix = np.asarray(to_dense(matrix), dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] < 4 or matrix.shape[1] == 0:
        raise ValueError("Dataset A evaluation requires at least four cells and one ITE feature.")
    if not np.isfinite(matrix).all():
        raise ValueError("The ITE matrix contains NaN or infinite values.")

    n_pcs = min(15, matrix.shape[0] - 1, matrix.shape[1] - 1)
    representation = StandardScaler().fit_transform(matrix)
    if n_pcs >= 2:
        representation = PCA(n_components=n_pcs, random_state=42).fit_transform(representation)
    representation = StandardScaler().fit_transform(representation)
    clusters = KMeans(n_clusters=4, n_init=50, random_state=42).fit_predict(representation)

    truth = pd.Index(list(labels))
    if len(truth) != matrix.shape[0] or truth.hasnans:
        raise ValueError("Each ITE row must have a known response-state label.")
    truth = truth.astype(str)
    return pd.Series({
        "ARI": adjusted_rand_score(truth, clusters),
        "NMI": normalized_mutual_info_score(truth, clusters, average_method="min"),
        "fixed_k": 4,
        "n_pcs": n_pcs if n_pcs >= 2 else 0,
    })


def align_ite_obs_names(
    ite: ad.AnnData,
    adata: ad.AnnData,
    *,
    condition_key: str,
    perturbed_label: str,
) -> pd.Index:
    """Return treated-cell IDs in source order, as used for Figure 4A/B."""
    if not ite.obs_names.is_unique:
        raise ValueError("ITE observation names must be unique.")
    mask = adata.obs[condition_key].astype(str).eq(str(perturbed_label)).to_numpy()
    treated = adata.obs_names[mask]
    if treated.empty:
        raise ValueError(f"No cells with {condition_key}={perturbed_label!r} in source data.")
    missing = treated.difference(ite.obs_names)
    if len(missing):
        raise ValueError(
            f"ITE is missing {len(missing)} treated cells; examples: {missing[:5].tolist()}"
        )
    return treated


def _evaluate_ite(
    ite_path: str | Path,
    adata: ad.AnnData,
    *,
    condition_key: str,
    perturbed_label: str,
    response_key: str,
) -> pd.Series:
    ite = ad.read_h5ad(ite_path)
    obs_names = align_ite_obs_names(
        ite, adata, condition_key=condition_key, perturbed_label=perturbed_label
    )
    return fixed_kmeans_ari_nmi(ite[obs_names].X, adata.obs.loc[obs_names, response_key])


def evaluate_ite_file(
    ite_path: str | Path,
    adata_path: str | Path,
    *,
    condition_key: str,
    perturbed_label: str,
    response_key: str,
) -> pd.Series:
    """Evaluate one ITE AnnData file using the Figure 4A/B protocol."""
    adata = ad.read_h5ad(adata_path)
    adata.obs_names_make_unique()
    return _evaluate_ite(
        ite_path, adata, condition_key=condition_key,
        perturbed_label=perturbed_label, response_key=response_key,
    )


def evaluate_ite_table(
    model_ites: Mapping[str, str | Path],
    adata_path: str | Path,
    *,
    condition_key: str,
    perturbed_label: str,
    response_key: str,
) -> pd.DataFrame:
    """Build the Dataset A input table for the Figure 4 plotting code."""
    adata = ad.read_h5ad(adata_path)
    adata.obs_names_make_unique()
    rows = []
    for model, ite_path in model_ites.items():
        scores = _evaluate_ite(
            ite_path, adata, condition_key=condition_key,
            perturbed_label=perturbed_label, response_key=response_key,
        )
        rows.append({
            "Model": model,
            "File": str(ite_path),
            "ARI_Response_state": scores["ARI"],
            "NMI_Response_state": scores["NMI"],
            "NMI_normalization": "min",
            "fixed_k": int(scores["fixed_k"]),
            "n_pcs": int(scores["n_pcs"]),
        })
    frame = pd.DataFrame(rows)
    for metric in ("ARI", "NMI"):
        frame[f"{metric}_rank"] = frame[f"{metric}_Response_state"].rank(
            ascending=False, method="min"
        ).astype(int)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Dataset A ITE files for Figure 4A/B.")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--ite", type=Path, help="Score one ITE file.")
    inputs.add_argument(
        "--model-ite", action="append", nargs=2, metavar=("MODEL", "FILE"),
        help="Name and ITE file for a model. Repeat to build the Figure 4A/B table.",
    )
    parser.add_argument("--adata", type=Path, required=True)
    parser.add_argument("--condition-key", default="Groups")
    parser.add_argument("--perturbed-label", default="2")
    parser.add_argument("--response-key", default="Response_state")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    options = {
        "condition_key": args.condition_key,
        "perturbed_label": args.perturbed_label,
        "response_key": args.response_key,
    }
    if args.ite is not None:
        scores = evaluate_ite_file(args.ite, args.adata, **options)
        result = scores.to_frame("score")
    else:
        model_ites = dict(args.model_ite)
        if len(model_ites) != len(args.model_ite):
            parser.error("Each --model-ite model name must be unique.")
        result = evaluate_ite_table(model_ites, args.adata, **options)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(args.out, index=args.ite is not None)
    else:
        print(result.to_string(index=args.ite is not None))


if __name__ == "__main__":
    main()
