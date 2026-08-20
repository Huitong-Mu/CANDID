"""CINEMA-OT baseline implementation used for comparison."""

from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import scanpy as sc
import scipy.stats as stats
from scipy import sparse
from sklearn.decomposition import FastICA
from sklearn.metrics import pairwise_distances

try:
    from candid.sinkhorn_knopp import SinkhornKnopp
except ImportError:  # pragma: no cover
    from sinkhorn_knopp import SinkhornKnopp


def to_dense(matrix) -> np.ndarray:
    return matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)


def xi_correlation(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Chatterjee's rank correlation coefficient."""

    x = np.asarray(x)
    y = np.asarray(y)
    order = np.argsort(stats.rankdata(x, method="ordinal"))
    y_rank = stats.rankdata(y, method="max") / len(y)
    y_ordered = y_rank[order]
    numerator = np.mean(np.abs(np.diff(y_ordered))) * (len(y) - 1) / (2 * len(y))
    g = stats.rankdata(-y, method="max") / len(y)
    denominator = np.mean(g * (1 - g))
    return float(1 - numerator / denominator) if denominator > 0 else 0.0


def weighted_quantile(
    values: np.ndarray,
    quantile: float,
    sample_weight: np.ndarray,
) -> np.ndarray:
    """Column-wise weighted quantile."""

    sorter = np.argsort(values, axis=0)
    values = np.take_along_axis(values, sorter, axis=0)
    weights = np.take_along_axis(
        np.broadcast_to(sample_weight[:, None], values.shape), sorter, axis=0
    )
    cdf = np.cumsum(weights, axis=0)
    cdf /= cdf[-1:, :]
    indices = np.argmax(cdf >= quantile, axis=0)
    return values[indices, np.arange(values.shape[1])]


def _source_weights_by_label(
    expr_labels: np.ndarray,
    ref_labels: np.ndarray,
) -> np.ndarray:
    weights = np.zeros(expr_labels.shape[0], dtype=float)
    for label in sorted(set(expr_labels)):
        expr_mask = expr_labels == label
        ref_count = int(np.sum(ref_labels == label))
        if expr_mask.sum() > 0:
            weights[expr_mask] = ref_count / expr_mask.sum()
    if weights.sum() <= 0:
        raise ValueError("No shared categories for preweighting.")
    return weights / weights.sum()


def cinema_ot(
    adata: ad.AnnData,
    *,
    condition_key: str,
    control_label: str,
    perturbed_label: str,
    n_components: int = 20,
    xi_threshold: float = 0.05,
    smoothness: float = 1e-4,
    sinkhorn_epsilon: float = 1e-1,
    preweight_key: str | None = None,
    mode: str = "parametric",
    marker_genes: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, ad.AnnData]:
    """Run CINEMA-OT and return CF representation, OT matrix and ITE AnnData."""

    data = adata.copy()
    data.obs_names_make_unique()
    data.var_names_make_unique()
    sc.pp.scale(data, max_value=10)
    sc.tl.pca(data, n_comps=max(50, n_components))

    ica = FastICA(
        n_components=n_components,
        random_state=0,
        whiten="arbitrary-variance",
    )
    components = ica.fit_transform(data.obsm["X_pca"][:, :n_components])
    condition = data.obs[condition_key].astype(str).to_numpy()
    group_vector = (condition == str(control_label)).astype(float)
    xi = np.array([xi_correlation(component, group_vector) for component in components.T])
    cf_mask = xi < xi_threshold
    if not cf_mask.any():
        cf_mask[np.argmin(xi)] = True
    cf = components[:, cf_mask]

    expr_mask = condition == str(perturbed_label)
    ref_mask = condition == str(control_label)
    cf_expr = cf[expr_mask]
    cf_ref = cf[ref_mask]
    distance = pairwise_distances(cf_expr, cf_ref, metric="sqeuclidean")
    median_distance = np.median(distance)
    if not np.isfinite(median_distance) or median_distance <= 0:
        median_distance = 1e-5
    affinity = np.exp(-(distance / median_distance) / smoothness)
    affinity = np.maximum(np.nan_to_num(affinity), 1e-20)

    n_expr, n_ref = affinity.shape
    source = np.ones(n_expr) / n_expr
    target = np.ones(n_ref) / n_ref
    if preweight_key is not None and preweight_key in data.obs:
        source = _source_weights_by_label(
            data.obs.loc[expr_mask, preweight_key].astype(str).to_numpy(),
            data.obs.loc[ref_mask, preweight_key].astype(str).to_numpy(),
        )

    transport = SinkhornKnopp(
        setr=source[:, None],
        setc=target[:, None],
        epsilon=sinkhorn_epsilon,
    ).fit(affinity)
    weights = transport / (transport.sum(axis=1, keepdims=True) + 1e-12)

    expression = to_dense(adata.X).astype(np.float32)
    x_expr = expression[expr_mask]
    x_ref = expression[ref_mask]
    if mode == "parametric":
        ite_matrix = x_expr - weights @ x_ref
        var = adata.var.copy()
    elif mode == "non_parametric":
        marker_mask = adata.var_names.isin(marker_genes or [])
        if marker_mask.sum() == 0:
            raise ValueError("non_parametric mode requires marker genes.")
        matched = np.vstack(
            [weighted_quantile(x_ref[:, marker_mask], 0.5, weights[i]) for i in range(n_expr)]
        )
        ite_matrix = x_expr[:, marker_mask] - matched
        var = adata.var.loc[marker_mask].copy()
    else:
        raise ValueError("mode must be 'parametric' or 'non_parametric'.")

    ite = ad.AnnData(
        X=np.asarray(ite_matrix, dtype=np.float32),
        obs=adata.obs.loc[expr_mask].copy(),
        var=var,
    )
    ite.obs_names = adata.obs_names[expr_mask]
    ite.obsm["latent"] = cf_expr.astype(np.float32)
    ite.uns["method"] = "CINEMA-OT"
    return cf.astype(np.float32), np.asarray(transport, dtype=np.float32), ite


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CINEMA-OT baseline.")
    parser.add_argument("--adata", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--condition-key", default="Groups")
    parser.add_argument("--control-label", default="1")
    parser.add_argument("--perturbed-label", default="2")
    parser.add_argument("--preweight-key", default="group")
    parser.add_argument("--tag", default=None)
    args = parser.parse_args()

    adata = ad.read_h5ad(args.adata)
    tag = args.tag or Path(args.adata).stem
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cf, transport, ite = cinema_ot(
        adata,
        condition_key=args.condition_key,
        control_label=args.control_label,
        perturbed_label=args.perturbed_label,
        preweight_key=args.preweight_key,
    )
    np.save(out_dir / f"cinemaot_{tag}_cf.npy", cf)
    np.save(out_dir / f"cinemaot_{tag}_transport.npy", transport)
    ite.write_h5ad(out_dir / f"cinemaot_{tag}_ite.h5ad", compression="gzip")


if __name__ == "__main__":
    main()
