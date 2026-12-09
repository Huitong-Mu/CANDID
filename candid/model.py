"""Core CANDID model interface.

This module implements the code path used by the manuscript analyses:

1. learn a perturbation-depleted background representation;
2. match perturbed cells to control cells in that representation by
   entropy-regularized optimal transport;
3. estimate cell-level individual treatment effects (ITEs).
"""

from __future__ import annotations

import logging
import os
import random
import tempfile
from pathlib import Path
from typing import Any, Iterable, Mapping

import anndata as ad
import numpy as np
import torch
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(tempfile.gettempdir(), "candid_numba_cache"))
os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "candid_matplotlib"))

import scanpy as sc

from .ot import matching_cost, solve_transport


LOGGER = logging.getLogger(__name__)

THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "OMP_MAX_ACTIVE_LEVELS": "1",
    "NUMBA_NUM_THREADS": "1",
    "NUMBA_THREADING_LAYER": "workqueue",
    "NUMBA_CACHE_DIR": os.path.join(tempfile.gettempdir(), "candid_numba_cache"),
    "MPLCONFIGDIR": os.path.join(tempfile.gettempdir(), "candid_matplotlib"),
}


def configure_runtime() -> None:
    """Limit low-level thread pools for reproducible laptop/workstation runs."""

    for key, value in THREAD_ENV.items():
        os.environ.setdefault(key, value)
    sc.settings.n_jobs = 1


def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy and PyTorch random number generators."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def to_dense_float32(matrix: Any) -> np.ndarray:
    """Return a dense `float32` NumPy array."""

    if sparse.issparse(matrix):
        matrix = matrix.toarray()
    return np.asarray(matrix, dtype=np.float32)


def scale_matrix(matrix: np.ndarray, max_value: float | None = 10.0) -> np.ndarray:
    """Apply per-gene z-score scaling with optional clipping."""

    x = np.asarray(matrix, dtype=np.float32)
    mean = x.mean(axis=0, keepdims=True)
    std = x.std(axis=0, ddof=1, keepdims=True)
    std[~np.isfinite(std) | (std == 0)] = 1.0
    scaled = (x - mean) / std
    if max_value is not None:
        scaled = np.clip(scaled, -float(max_value), float(max_value))
    return scaled.astype(np.float32, copy=False)


def prepare_expression_matrix(
    adata: ad.AnnData,
    *,
    layer: str | None = None,
    transform: str = "log1p_scale",
    scale_max_value: float = 10.0,
) -> np.ndarray:
    """Prepare the expression matrix used for ITE subtraction."""

    source = adata.X if layer is None else adata.layers[layer]
    x = to_dense_float32(source)
    transform = (transform or "raw").lower()

    if transform in {"raw", "none"}:
        return x
    if transform in {"scale", "scaled"}:
        return scale_matrix(x, max_value=scale_max_value)
    if transform in {"log1p", "log"}:
        library_size = x.sum(axis=1, keepdims=True)
        library_size[library_size <= 0] = 1.0
        return np.log1p(x / library_size * 1e4).astype(np.float32, copy=False)
    if transform in {"log1p_scale", "log_scale", "normalize_log1p_scale"}:
        library_size = x.sum(axis=1, keepdims=True)
        library_size[library_size <= 0] = 1.0
        x = np.log1p(x / library_size * 1e4)
        return scale_matrix(x, max_value=scale_max_value)

    raise ValueError(
        "expression_transform must be one of: raw, scale, log1p, log1p_scale"
    )


def make_ari_representation(
    ite_matrix: np.ndarray,
    *,
    n_pcs: int = 15,
    scale: bool = True,
    random_state: int = 42,
) -> np.ndarray:
    """Construct the PCA representation used for ITE ARI/NMI evaluation."""

    x = to_dense_float32(ite_matrix)
    if scale:
        x = StandardScaler().fit_transform(x)
    n_components = min(int(n_pcs), x.shape[0] - 1, x.shape[1] - 1)
    if n_components < 2:
        return x.astype(np.float32, copy=False)
    rep = PCA(n_components=n_components, random_state=random_state).fit_transform(x)
    rep = StandardScaler().fit_transform(rep)
    return rep.astype(np.float32, copy=False)


def _load_backend():
    """Load the representation backend only when it is needed."""

    try:
        import cpa as backend
    except ImportError as exc:  # pragma: no cover - dependency error is user-facing.
        raise ImportError(
            "The representation backend is required for CANDID CF learning. Install cpa-tools and "
            "scvi-tools in the analysis environment."
        ) from exc
    return backend


def _reset_backend_registry(adata: ad.AnnData, backend: Any) -> None:
    """Remove stale model registration state from an AnnData object."""

    for key in list(adata.uns):
        if str(key).startswith("_scvi"):
            del adata.uns[key]
    for attr in ("covars_encoder", "pert_encoder", "pert_smiles_map"):
        if hasattr(backend.CPA, attr):
            setattr(backend.CPA, attr, None)


def _extract_latent_array(obj: Any) -> np.ndarray:
    """Normalize latent outputs across backend/scvi versions."""

    if isinstance(obj, (list, tuple)):
        return np.vstack([_extract_latent_array(item) for item in obj])
    if isinstance(obj, Mapping):
        for key in ("latent_basal", "z_basal", "basal"):
            if key in obj:
                return _extract_latent_array(obj[key])
        return _extract_latent_array(next(iter(obj.values())))
    if isinstance(obj, ad.AnnData):
        for key in ("latent_basal", "X_latent", "z_basal"):
            if key in obj.obsm:
                return _extract_latent_array(obj.obsm[key])
        return _extract_latent_array(obj.X)
    if torch.is_tensor(obj):
        return obj.detach().cpu().numpy()
    return np.asarray(obj)


def _save_npy(array: np.ndarray, path: str | Path) -> Path:
    output_path = Path(path).with_suffix(".npy")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, np.asarray(array, dtype=np.float32))
    return output_path


def learn_background_space(
    adata: ad.AnnData,
    obs_label: str = "condition",
    ref_label: str = "Control",
    expr_label: str | None = "Disease",
    output_path: str | Path = "background_space.npy",
    dosage_key: str | None = None,
    covariate_keys: Iterable[str] | None = None,
    batch_key: str | None = None,
    layer: str | None = None,
    scale_input: bool = True,
    scale_max_value: float = 10.0,
    latent_dim: int = 40,
    recon_loss: str = "gauss",
    doser_type: str = "linear",
    max_comb_len: int = 1,
    max_epochs: int = 400,
    batch_size: int = 512,
    model_params: Mapping[str, Any] | None = None,
    trainer_params: Mapping[str, Any] | None = None,
    model_save_path: str | Path | None = None,
    seed: int = 42,
    *,
    log1p_input: bool = False,
    early_stopping_patience: int = 30,
    check_val_every_n_epoch: int = 10,
    model_condition_key: str = "model_condition",
    remap_control: bool = True,
) -> tuple[np.ndarray, Any]:
    """Train the representation model and return the background latent matrix.

    Cell-type labels are not used as covariates by default so that intrinsic
    cellular-state structure remains available for OT matching and evaluation.
    """

    backend = _load_backend()
    configure_runtime()
    set_seed(seed)

    if obs_label not in adata.obs:
        raise KeyError(f"AnnData.obs does not contain {obs_label!r}.")

    data = adata.copy()
    data.obs[obs_label] = data.obs[obs_label].astype(str)
    labels = set(data.obs[obs_label])
    if str(ref_label) not in labels:
        raise ValueError(f"ref_label={ref_label!r} is absent from {obs_label!r}.")
    if expr_label is not None and str(expr_label) not in labels:
        raise ValueError(f"expr_label={expr_label!r} is absent from {obs_label!r}.")

    covariates = list(dict.fromkeys(covariate_keys or []))
    if batch_key in covariates:
        covariates.remove(batch_key)
    for key in covariates + ([batch_key] if batch_key else []):
        if key not in data.obs:
            raise KeyError(f"AnnData.obs does not contain covariate {key!r}.")
        data.obs[key] = data.obs[key].astype(str).astype("category")

    backend_layer = layer
    if scale_input:
        if recon_loss.lower() != "gauss":
            raise ValueError("scale_input=True requires recon_loss='gauss'.")
        if layer is not None:
            if layer not in data.layers:
                raise KeyError(f"AnnData.layers does not contain {layer!r}.")
            data.X = data.layers[layer].copy()
            backend_layer = None
        sc.pp.scale(data, max_value=scale_max_value)
        is_count_data = False
    else:
        is_count_data = recon_loss.lower() in {"nb", "zinb"}
    if log1p_input:
        if scale_input or is_count_data or layer is not None:
            raise ValueError("log1p_input requires unscaled Gaussian input from adata.X.")
        sc.pp.log1p(data)

    data.obs[model_condition_key] = data.obs[obs_label].astype(str)
    if remap_control:
        data.obs.loc[data.obs[obs_label] == str(ref_label), model_condition_key] = "control"
    data.obs[model_condition_key] = data.obs[model_condition_key].astype("category")

    if dosage_key is not None:
        if dosage_key not in data.obs:
            raise KeyError(f"AnnData.obs does not contain dosage_key={dosage_key!r}.")
        data.obs[dosage_key] = data.obs[dosage_key].astype(float)

    _reset_backend_registry(data, backend)
    backend.CPA.setup_anndata(
        data,
        perturbation_key=model_condition_key,
        control_group="control",
        dosage_key=dosage_key,
        batch_key=batch_key,
        layer=backend_layer,
        categorical_covariate_keys=covariates,
        is_count_data=is_count_data,
        max_comb_len=max_comb_len,
    )

    params = {
        "n_latent": latent_dim,
        "recon_loss": recon_loss,
        "doser_type": doser_type,
        "n_hidden_encoder": 256,
        "n_layers_encoder": 2,
        "n_hidden_decoder": 512,
        "n_layers_decoder": 2,
        "variational": True,
        "seed": seed,
    }
    params.update(model_params or {})

    plan = {
        "lr": 1e-4,
        "adv_lr": 1e-4,
        "n_epochs_kl_warmup": 150,
        "reg_adv": 20.0,
        "do_clip_grad": True,
        "gradient_clip_value": 0.5,
    }
    plan.update(trainer_params or {})

    model = backend.CPA(adata=data, **params)
    LOGGER.info("Training background model: epochs=%s, batch_size=%s", max_epochs, batch_size)
    model.train(
        max_epochs=max_epochs,
        use_gpu=torch.cuda.is_available(),
        batch_size=batch_size,
        plan_kwargs=plan,
        early_stopping_patience=early_stopping_patience,
        check_val_every_n_epoch=check_val_every_n_epoch,
        save_path=False,
    )

    latent = _extract_latent_array(model.get_latent_representation(data)).astype(
        np.float32, copy=False
    )
    if latent.ndim != 2 or latent.shape[0] != data.n_obs:
        raise ValueError(
            f"Unexpected CF matrix shape {latent.shape}; expected "
            f"({data.n_obs}, n_latent)."
        )

    saved_path = _save_npy(latent, output_path)
    data.obsm["X_background"] = latent
    if model_save_path is not None:
        model.save(str(model_save_path), overwrite=True)
    LOGGER.info("Saved CF matrix with shape %s to %s", latent.shape, saved_path)
    return latent, model


def weighted_quantile(
    values: np.ndarray,
    quantile: float = 0.5,
    sample_weight: np.ndarray | None = None,
) -> np.ndarray:
    """Compute a weighted quantile for each gene/column."""

    values = np.asarray(values)
    if values.ndim != 2:
        raise ValueError("values must be a 2D array.")
    weights = (
        np.ones(values.shape[0], dtype=float)
        if sample_weight is None
        else np.asarray(sample_weight, dtype=float).reshape(-1)
    )
    if weights.size != values.shape[0] or weights.sum() <= 0:
        raise ValueError("sample_weight must match the number of cells and sum to > 0.")
    if not 0 <= float(quantile) <= 1:
        raise ValueError("quantile must be in [0, 1].")

    sorter = np.argsort(values, axis=0)
    sorted_values = np.take_along_axis(values, sorter, axis=0)
    sorted_weights = np.take_along_axis(
        np.broadcast_to(weights[:, None], values.shape), sorter, axis=0
    )
    cdf = np.cumsum(sorted_weights, axis=0)
    cdf /= cdf[-1:, :]
    indices = np.argmax(cdf >= float(quantile), axis=0)
    return sorted_values[indices, np.arange(values.shape[1])]


def _smooth_effects_by_group(matrix, latent, groups, neighbors, strength):
    smoothed = np.asarray(matrix, dtype=np.float32).copy()
    for group in np.unique(groups):
        idx = np.flatnonzero(groups == group)
        if idx.size < 3:
            continue
        group_latent = latent[idx]
        k = min(neighbors, idx.size)
        model = NearestNeighbors(n_neighbors=k).fit(group_latent)
        distances, indices = model.kneighbors(group_latent)
        scale = np.median(distances[:, 1:])
        scale = scale if np.isfinite(scale) and scale > 0 else 1.0
        weights = np.exp(-(distances ** 2) / (2 * scale ** 2))
        weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
        local = np.einsum("ij,ijk->ik", weights, smoothed[idx][indices])
        smoothed[idx] = (1.0 - strength) * smoothed[idx] + strength * local
    return smoothed


def estimate_treatment_effects(
    adata: ad.AnnData,
    cf_matrix: np.ndarray,
    obs_label: str,
    ref_label: str,
    expr_label: str,
    smoothness: float = 1e-4,
    eps: float = 1e-1,
    mode: str = "parametric",
    marker: Iterable[str] | None = None,
    preweight_label: str | None = None,
    expression_layer: str | None = None,
    expression_transform: str = "log1p_scale",
    expression_scale_max_value: float = 10.0,
    distance_metric: str = "sqeuclidean",
    ari_rep_n_pcs: int = 15,
    enforce_preweight_match: bool = False,
    *,
    ot_method: str = "affinity",
    ot_max_iterations: int | None = None,
    effect_smoothing_neighbors: int = 30,
    effect_smoothing_strength: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, ad.AnnData, np.ndarray]:
    """Estimate CANDID ITEs by OT matching in the CF space."""

    set_seed(42)
    if obs_label not in adata.obs:
        raise KeyError(f"AnnData.obs does not contain {obs_label!r}.")

    labels = adata.obs[obs_label].astype(str).to_numpy()
    expr_mask = labels == str(expr_label)
    ref_mask = labels == str(ref_label)
    if not expr_mask.any() or not ref_mask.any():
        raise ValueError("Both perturbed and control cells are required.")

    cf = np.asarray(cf_matrix, dtype=np.float32)
    if cf.ndim != 2 or cf.shape[0] != adata.n_obs:
        raise ValueError(
            f"cf_matrix shape {cf.shape} is incompatible with n_obs={adata.n_obs}."
        )
    if cf.shape[1] == 0:
        raise ValueError("cf_matrix must contain at least one latent dimension.")

    cf_expr = cf[expr_mask]
    cf_ref = cf[ref_mask]
    cost = matching_cost(cf_expr, cf_ref, metric=distance_metric)
    expr_type = ref_type = None
    if preweight_label is not None:
        if preweight_label not in adata.obs:
            raise KeyError(f"AnnData.obs does not contain {preweight_label!r}.")
        expr_type = adata.obs.loc[expr_mask, preweight_label].astype(str).to_numpy()
        ref_type = adata.obs.loc[ref_mask, preweight_label].astype(str).to_numpy()

    transport = solve_transport(
        cost, method=ot_method, smoothness=smoothness, epsilon=eps,
        source_groups=expr_type, target_groups=ref_type,
        mask_cross_group=enforce_preweight_match, max_iterations=ot_max_iterations,
    )
    rows = transport.sum(axis=1, keepdims=True)
    if ot_method == "affinity":
        weights = transport / (rows + 1e-12)
    else:
        weights = transport / np.maximum(rows, 1e-15)
    n_expr = cf_expr.shape[0]

    expression = prepare_expression_matrix(
        adata,
        layer=expression_layer,
        transform=expression_transform,
        scale_max_value=expression_scale_max_value,
    )
    x_expr = to_dense_float32(expression[expr_mask])
    x_ref = to_dense_float32(expression[ref_mask])
    embedding = cf_expr - weights @ cf_ref

    mode_key = mode.lower().replace("-", "_")
    if mode_key == "parametric":
        ite_matrix = x_expr - weights @ x_ref
        var = adata.var.copy()
    elif mode_key == "non_parametric":
        marker_mask = adata.var_names.isin(list(marker or []))
        if marker_mask.sum() == 0:
            raise ValueError("non_parametric mode requires marker genes in adata.var_names.")
        matched = np.vstack(
            [weighted_quantile(x_ref[:, marker_mask], 0.5, weights[i]) for i in range(n_expr)]
        )
        ite_matrix = x_expr[:, marker_mask] - matched
        var = adata.var.loc[marker_mask].copy()
    else:
        raise ValueError("mode must be 'parametric' or 'non_parametric'.")

    raw_ite = ite_matrix
    if effect_smoothing_strength:
        if (expr_type is None or mode_key != "parametric"
                or effect_smoothing_neighbors < 2 or not 0 < effect_smoothing_strength <= 1):
            raise ValueError("Effect smoothing requires parametric effects, group labels, "
                             "at least two neighbors and strength in (0, 1].")
        ite_matrix = _smooth_effects_by_group(
            ite_matrix, cf_expr, expr_type, effect_smoothing_neighbors, effect_smoothing_strength
        )

    ite = ad.AnnData(
        X=np.asarray(ite_matrix, dtype=np.float32),
        obs=adata.obs.loc[expr_mask].copy(),
        var=var,
    )
    ite.obs_names = adata.obs_names[expr_mask]
    ite.obsm["X_embedding"] = np.asarray(embedding, dtype=np.float32)
    ite.obsm["X_ari"] = make_ari_representation(
        ite_matrix, n_pcs=ari_rep_n_pcs, random_state=42
    )
    ite.obsm["latent"] = cf_expr
    if effect_smoothing_strength:
        ite.layers["ite_raw"] = np.asarray(raw_ite, dtype=np.float32)
    ite.uns["candid"] = {
        "obs_label": obs_label,
        "ref_label": str(ref_label),
        "expr_label": str(expr_label),
        "preweight_label": preweight_label,
        "expression_transform": expression_transform,
        "smoothness": float(smoothness),
        "ot_method": ot_method,
        "effect_smoothing_strength": float(effect_smoothing_strength),
    }
    if ot_method in {"affinity", "simulation"}:
        ite.uns["candid"]["sinkhorn_epsilon"] = float(eps)
    return cf, transport, ite, np.asarray(ite_matrix, dtype=np.float32)
