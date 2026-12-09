#!/usr/bin/env python
"""Train official CellFlow OTFM and export cell-level treatment effects.

CellFlow is a forward generative model: it transports observed control cells to
the treated distribution.  Consequently, its ITE rows are indexed by control
cells and are defined as predicted-treated minus observed-control expression.
This is the native estimand of CellFlow and avoids using response labels or the
counterfactual-truth layers during training or prediction.

The official model is trained in PCA space, as recommended by the CellFlow
tutorial, and predictions are inverse-transformed to the same
log1p(normalize_total=1e4) gene-expression scale used by the other methods.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import platform
from pathlib import Path

os.environ.setdefault("NUMBA_CACHE_DIR", "/private/tmp/cellflow-numba-cache")
os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/cellflow-mpl-cache")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_PLATFORM_NAME", "cpu")
for _key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_key, "1")

import anndata as ad
import jax
import numpy as np
import optax
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA

import cellflow
from cellflow.model import CellFlow
from cellflow.utils import match_linear


def dense_float32(matrix) -> np.ndarray:
    if sparse.issparse(matrix):
        matrix = matrix.toarray()
    matrix = np.asarray(matrix, dtype=np.float32)
    if not np.isfinite(matrix).all():
        raise ValueError("Expression matrix contains NaN or infinite values.")
    return matrix


def log1p_normalize_total(matrix, target_sum: float = 1e4) -> np.ndarray:
    matrix = dense_float32(matrix)
    totals = matrix.sum(axis=1, keepdims=True)
    totals[totals <= 0] = 1.0
    return np.log1p(matrix / totals * target_sum).astype(np.float32)


def package_version() -> str:
    try:
        from importlib.metadata import version

        return version("cellflow-tools")
    except Exception:
        return getattr(cellflow, "__version__", "unknown")


def condition_table(data: ad.AnnData) -> pd.DataFrame:
    """One treated condition for each cell-state-specific source population."""

    states = pd.Index(data.obs["cell_state"].drop_duplicates().tolist())
    return pd.DataFrame(
        {
            "treatment": np.ones(len(states), dtype=np.float32),
            "cell_state": states,
            "condition_id": [f"treated_state_{value}" for value in states],
        }
    )


def reassemble_predictions(
    predictions: dict[str, np.ndarray],
    controls: ad.AnnData,
) -> np.ndarray:
    """Put per-state CellFlow predictions back in control-cell row order."""

    result = np.empty_like(np.asarray(controls.obsm["X_cellflow_pca"], dtype=np.float32))
    for state in controls.obs["cell_state"].drop_duplicates().tolist():
        key = f"treated_state_{state}"
        if key not in predictions:
            raise KeyError(f"CellFlow prediction is missing condition {key!r}.")
        mask = controls.obs["cell_state"].eq(state).to_numpy()
        block = np.asarray(predictions[key], dtype=np.float32)
        block = np.squeeze(block)
        if block.ndim == 1:
            block = block[None, :]
        if block.shape != result[mask].shape:
            raise ValueError(
                f"Unexpected prediction shape for {key}: {block.shape}; "
                f"expected {result[mask].shape}."
            )
        result[mask] = block
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adata", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--iterations", type=int, default=5_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--pca-components", type=int, default=50)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--condition-dim", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--ot-epsilon", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--save-model", action="store_true")
    parser.add_argument(
        "--output-treated",
        action="store_true",
        help="Train the reverse treated-to-control map and export ITEs indexed by treated cells.",
    )
    args = parser.parse_args()

    source_path = args.adata.resolve()
    output_dir = args.out_dir.resolve() / "CellFlow"
    output_path = output_dir / f"{source_path.stem}_ite.h5ad"
    run_path = output_dir / f"{source_path.stem}_run.json"
    model_dir = output_dir / "models"
    if output_path.exists() and not args.force:
        print(f"skip existing CellFlow output: {output_path}", flush=True)
        return

    np.random.seed(args.seed)
    source = ad.read_h5ad(source_path)
    source.obs_names_make_unique()
    source.var_names_make_unique()
    for key in ("Groups", "group"):
        if key not in source.obs:
            raise KeyError(f"Required column {key!r} is absent from {source_path}.")

    expression = log1p_normalize_total(source.X)
    n_components = min(args.pca_components, source.n_obs - 1, source.n_vars - 1)
    pca = PCA(n_components=n_components, random_state=args.seed)
    representation = pca.fit_transform(expression).astype(np.float32)

    data = source.copy()
    data.X = expression
    data.obsm["X_cellflow_pca"] = representation
    original_control = data.obs["Groups"].astype(str).eq("1")
    if args.output_treated:
        # The legacy Dataset A files are indexed by treated cells.  Use the
        # same official CellFlow model in the reverse direction so that the
        # exported counterfactual is control expression for each treated cell.
        data.obs["is_control"] = (~original_control).astype("boolean")
        data.obs["treatment"] = original_control.astype(np.float32)
    else:
        data.obs["is_control"] = original_control.astype("boolean")
        data.obs["treatment"] = (~original_control).astype(np.float32)
    # Keep the split key numeric/string-stable across train and prediction.
    data.obs["cell_state"] = data.obs["group"].astype(str)

    cf = CellFlow(data, solver="otfm")
    cf.prepare_data(
        sample_rep="X_cellflow_pca",
        control_key="is_control",
        perturbation_covariates={"treatment": ("treatment",)},
        split_covariates=["cell_state"],
        max_combination_length=1,
        null_value=0.0,
    )
    hidden = int(args.hidden_dim)
    condition = int(args.condition_dim)
    cf.prepare_model(
        condition_mode="deterministic",
        regularization=0.0,
        pooling="mean",
        pooling_kwargs={},
        layers_before_pool={
            "treatment": {
                "layer_type": "mlp",
                "dims": [condition, condition],
                "dropout_rate": 0.0,
            }
        },
        layers_after_pool={
            "layer_type": "mlp",
            "dims": [condition, condition],
            "dropout_rate": 0.0,
        },
        condition_embedding_dim=condition,
        cond_output_dropout=0.0,
        condition_encoder_kwargs={},
        pool_sample_covariates=True,
        time_freqs=64,
        time_encoder_dims=[128, 128],
        time_encoder_dropout=0.0,
        hidden_dims=[hidden, hidden],
        hidden_dropout=0.0,
        conditioning="concatenation",
        decoder_dims=[hidden, hidden],
        decoder_dropout=0.0,
        probability_path={"constant_noise": 0.1},
        match_fn=functools.partial(
            match_linear,
            epsilon=float(args.ot_epsilon),
            tau_a=1.0,
            tau_b=1.0,
        ),
        optimizer=optax.MultiSteps(optax.adam(args.learning_rate), every_k_schedule=5),
        solver_kwargs={},
        layer_norm_before_concatenation=False,
        linear_projection_before_concatenation=False,
        seed=args.seed,
    )
    cf.train(
        num_iterations=args.iterations,
        batch_size=args.batch_size,
        callbacks=[],
        valid_freq=max(args.iterations + 1, 10_000),
    )

    control_mask = data.obs["is_control"].astype(bool).to_numpy()
    controls = data[control_mask].copy()
    predictions = cf.predict(
        adata=controls,
        sample_rep="X_cellflow_pca",
        covariate_data=condition_table(data),
        condition_id_key="condition_id",
    )
    if predictions is None:
        raise RuntimeError("CellFlow returned no predictions.")
    predicted_pca = reassemble_predictions(predictions, controls)
    predicted_treated = pca.inverse_transform(predicted_pca).astype(np.float32)
    observed_source = expression[control_mask]
    if args.output_treated:
        # Here source cells are original treated cells and predictions are
        # counterfactual controls: observed treated - predicted control.
        ite = (observed_source - predicted_treated).astype(np.float32)
    else:
        ite = (predicted_treated - observed_source).astype(np.float32)
    if not np.isfinite(ite).all():
        raise FloatingPointError("CellFlow produced non-finite ITE values.")

    result = ad.AnnData(
        X=ite,
        obs=source.obs.loc[controls.obs_names].copy(),
        var=source.var.copy(),
    )
    result.obs_names = controls.obs_names.copy()
    metadata = {
        "method": "CellFlow",
        "official_package": "cellflow-tools",
        "official_version": package_version(),
        "official_repository": "https://github.com/theislab/CellFlow",
        "solver": "otfm",
        "direction": (
            "observed treated -> predicted control"
            if args.output_treated
            else "observed control -> predicted treated"
        ),
        "ITE_definition": (
            "observed treated - predicted control"
            if args.output_treated
            else "predicted treated - observed control"
        ),
        "evaluation_scale": "log1p(normalize_total=1e4)",
        "training_uses_response_labels": False,
        "training_uses_counterfactual_truth_layers": False,
        "split_covariate": "group (cell state)",
        "iterations": int(args.iterations),
        "batch_size": int(args.batch_size),
        "pca_components": int(n_components),
        "pca_explained_variance": float(pca.explained_variance_ratio_.sum()),
        "hidden_dim": hidden,
        "condition_embedding_dim": condition,
        "learning_rate": float(args.learning_rate),
        "optimizer_accumulation_steps": 5,
        "ot_epsilon": float(args.ot_epsilon),
        "seed": int(args.seed),
        "jax_platform": jax.default_backend(),
        "python": platform.python_version(),
        "n_training_cells": int(data.n_obs),
        "n_output_cells": int(result.n_obs),
        "output_index": "treated cells" if args.output_treated else "control cells",
    }
    result.uns["method"] = "CellFlow"
    result.uns["evaluation_scale"] = metadata["evaluation_scale"]
    result.uns["run_parameters"] = metadata
    output_dir.mkdir(parents=True, exist_ok=True)
    result.write_h5ad(output_path, compression="gzip")
    run_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.save_model:
        model_dir.mkdir(parents=True, exist_ok=True)
        cf.save(model_dir, file_prefix=source_path.stem, overwrite=True)
    print(f"saved {output_path} ({result.shape})", flush=True)


if __name__ == "__main__":
    main()
