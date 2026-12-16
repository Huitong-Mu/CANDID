"""Shared CANDID experiment runner used by the dataset-specific scripts."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("OMP_MAX_ACTIVE_LEVELS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

import anndata as ad
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from candid import (
    estimate_treatment_effects, learn_background_space, matching_cost,
    relaxed_control_transport, solve_transport,
)
from candid.model import _extract_latent_array, _load_backend, prepare_expression_matrix


_SIMULATION_MODEL = {
    "n_layers_encoder": 3,
    "use_batch_norm_encoder": True,
    "use_layer_norm_encoder": False,
    "use_batch_norm_decoder": False,
    "use_layer_norm_decoder": True,
    "dropout_rate_encoder": 0.0,
    "dropout_rate_decoder": 0.1,
}
_SIMULATION_PLAN = {
    "lr": 5e-4, "wd": 4e-7, "adv_lr": 3e-4, "adv_wd": 4e-7,
    "n_epochs_kl_warmup": 50, "n_epochs_pretrain_ae": 20,
    "n_epochs_adv_warmup": 30, "n_epochs_mixup_warmup": 0, "mixup_alpha": 0.0,
    "adv_steps": 5, "n_hidden_adv": 128, "n_layers_adv": 3,
    "use_batch_norm_adv": True, "use_layer_norm_adv": False, "dropout_rate_adv": 0.3,
    "reg_adv": 150.0, "pen_adv": 10.0, "adv_loss": "cce",
    "doser_lr": 5e-4, "step_size_lr": 10,
}
_BINARY_PLAN = {"lr": 1e-4, "adv_lr": 2e-4, "reg_adv": 30.0, "n_epochs_kl_warmup": 100}
_PBMC_COUNTS = {
    "layer": "counts", "dosage_key": "dose", "recon_loss": "nb",
    "scale_input": False, "latent_dim": 20, "model_condition_key": "cpa_condition",
}
_SCGPT_ENCODER = {
    "max_epochs": 200, "batch_size": 1024, "latent_dim": 20, "trainer_params": _BINARY_PLAN,
}

# Training and transport settings are independent because held-out analyses
# can use a fitted encoder to construct different target and reference sets.
TRAINING = {
    "legacy": {"max_epochs": 200},
    "simulation_a": {
        "max_epochs": 300, "batch_size": 256, "scale_input": False, "log1p_input": True,
        "model_params": _SIMULATION_MODEL, "trainer_params": _SIMULATION_PLAN,
        "early_stopping_patience": 20, "check_val_every_n_epoch": 5,
        "model_condition_key": "Groups", "remap_control": False,
    },
    "simulation_b": {"max_epochs": 200, "scale_input": False},
    "ad": {"max_epochs": 400, "model_condition_key": "cpa_condition"},
    "ad_loo": {"max_epochs": 300, "model_condition_key": "cpa_condition"},
    "pbmc_pooled": {
        **_PBMC_COUNTS, "max_epochs": 500, "batch_size": 256, "trainer_params": _BINARY_PLAN,
    },
    "pbmc_heldout": {
        **_PBMC_COUNTS, "max_epochs": 20, "batch_size": 1024,
        "trainer_params": {**_BINARY_PLAN, "n_epochs_kl_warmup": 20},
    },
    "replogle_initial": dict(_SCGPT_ENCODER),
    "replogle": {
        "max_epochs": 60, "batch_size": 512, "latent_dim": 20,
        "trainer_params": {**_BINARY_PLAN, "n_epochs_kl_warmup": 30},
    },
    "replogle_compact": {
        "max_epochs": 60, "batch_size": 512, "latent_dim": 12,
        "trainer_params": {**_BINARY_PLAN, "n_epochs_kl_warmup": 30, "reg_adv": 40.0},
    },
    "replogle_state_preserving": {
        "max_epochs": 60, "batch_size": 512, "latent_dim": 40,
        "trainer_params": {**_BINARY_PLAN, "n_epochs_kl_warmup": 30, "reg_adv": 10.0},
    },
    "scgpt_encoder": dict(_SCGPT_ENCODER),
}
TRAINING["simulation_a_200"] = {**TRAINING["simulation_a"], "max_epochs": 200}

TRANSPORT = {
    "legacy": {},
    "simulation_a": {
        "ot_method": "simulation", "smoothness": 1e-3, "eps": 1e-2,
        "expression_transform": "log1p",
    },
    "simulation_b": {"expression_transform": "raw", "enforce_preweight_match": True},
    "ad": {
        "ot_method": "log_block", "smoothness": 0.05, "ot_max_iterations": 1000,
        "expression_transform": "raw", "effect_smoothing_strength": 0.35,
        "effect_smoothing_neighbors": 30,
    },
    "ad_loo": {
        "ot_method": "log", "smoothness": 0.05, "ot_max_iterations": 200,
        "expression_transform": "raw",
    },
    "pbmc_pooled": {
        "ot_method": "log", "smoothness": 0.05, "ot_max_iterations": 500,
        "expression_transform": "raw",
    },
    "replogle": {"smoothness": 0.05, "eps": 0.1, "expression_transform": "raw"},
}
TRANSPORT["simulation_a_200"] = dict(TRANSPORT["simulation_a"])
TRANSPORT["replogle_initial"] = dict(TRANSPORT["replogle"])
TRANSPORT["replogle_compact"] = dict(TRANSPORT["replogle"])
TRANSPORT["replogle_state_preserving"] = dict(TRANSPORT["replogle"])

SCGPT_TRAINING = {
    "random_epochs": 15, "hard_epochs": 10, "soft_epochs": 10, "batch_size": 64,
    "lr": 1e-4, "lr_gamma": 0.9, "max_sequence_length": 1536, "seed": 42,
    "split": "simulation", "split_seed": 1, "amp": True, "gradient_clip_norm": 1.0,
    "optimizer": "Adam", "adam_betas": (0.9, 0.999), "adam_eps": 1e-8,
    "scheduler": "StepLR", "validation_metric": "pearson",
}
# Replogle recovery uses one fit per perturbation, on that perturbation's A
# cells and the shared A controls. None denotes the affinity coupling.
# The third value is the percentile-score shrinkage prior multiplier.
REPLOGLE_RECIPES = {
    "RPL3": ("replogle_compact", None, None),
    "RPS3": ("replogle", 0.5, 0.25),
    "UBL5": ("replogle", 0.5, None),
    "SF3B1": ("replogle", 0.5, None),
    "TIMM9": ("replogle", 0.5, None),
    "TIMM8A": ("replogle_state_preserving", None, None),
    "BUB1": ("replogle", None, None),
    "CDK1": ("replogle", 2.0, None),
    "FBL": ("replogle", 2.0, None),
    "GAR1": ("replogle_compact", 0.5, None),
    "POLR2A": ("replogle", 2.0, None),
    "SUPT5H": ("replogle", 0.5, None),
}


def _coerce_label(value: str):
    return int(value) if str(value).isdigit() else value


def fit_background(
    adata, *, profile, obs_label, ref_label, expr_label, output_path,
    max_epochs=None, latent_dim=None, seed=42, batch_size=None,
):
    """Fit the encoder on the supplied cells with the selected training settings."""
    settings = dict(TRAINING[profile])
    if max_epochs is not None:
        settings["max_epochs"] = max_epochs
    if latent_dim is not None:
        settings["latent_dim"] = latent_dim
    if batch_size is not None:
        settings["batch_size"] = batch_size
    if profile == "pbmc_heldout":
        settings["trainer_params"] = {
            **settings["trainer_params"], "n_epochs_kl_warmup": min(100, settings["max_epochs"]),
        }
    if settings.get("dosage_key") == "dose":
        adata = adata.copy()
        adata.obs["dose"] = 1.0
    return learn_background_space(
        adata, obs_label=obs_label, ref_label=ref_label, expr_label=expr_label,
        output_path=output_path, seed=seed, **settings,
    )


def fit_and_match(
    adata, *, profile, obs_label, ref_label, expr_label, output_path,
    preweight_label=None, max_epochs=None, latent_dim=None, seed=42, transport_overrides=None,
):
    """Fit and match cells from the same analysis dataset."""
    options = {**TRANSPORT[profile], **(transport_overrides or {})}
    if profile == "simulation_b":
        # Figure 4C/D uses a CP10K-log matrix before both stages.
        columns = [key for key in (obs_label, preweight_label) if key is not None]
        adata = ad.AnnData(
            X=prepare_expression_matrix(adata, transform="log1p"),
            obs=adata.obs.loc[:, list(dict.fromkeys(columns))].copy(),
            var=adata.var.iloc[:, :0].copy(),
        )
    cf, _ = fit_background(
        adata, profile=profile, obs_label=obs_label, ref_label=ref_label,
        expr_label=expr_label, output_path=output_path, max_epochs=max_epochs,
        latent_dim=latent_dim, seed=seed,
    )
    if profile in {"simulation_a", "simulation_a_200"}:
        # The historical encoder log-transformed its input in place. The
        # subsequent OT effect step normalized and log-transformed that matrix.
        import scanpy as sc

        adata = adata.copy()
        sc.pp.log1p(adata)
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        options["expression_transform"] = "raw"
    cf, transport, effect, _ = estimate_treatment_effects(
        adata, cf, obs_label=obs_label, ref_label=ref_label, expr_label=expr_label,
        preweight_label=preweight_label, **options,
    )
    effect.uns["candid_profile"] = profile
    effect.uns["candid_epochs"] = int(
        TRAINING[profile]["max_epochs"] if max_epochs is None else max_epochs
    )
    return cf, transport, effect


def score_replogle(adata, cf, target):
    """Score a Replogle perturbation from its fitted A-only AnnData and CF."""
    _, penalty, prior_scale = REPLOGLE_RECIPES[target]
    if set(adata.obs["split"].astype(str)) != {"A"}:
        raise ValueError("Replogle ranking uses only estimation cells (split A).")
    labels = adata.obs["perturbation"].astype(str)
    if set(labels) != {"control", target}:
        raise ValueError("Supply the target and its A controls in fitted cell order.")
    case = labels.eq(target).to_numpy()
    if len(cf) != len(case):
        raise ValueError("CF and expression must have the same cells in the same order.")

    if penalty is None:
        transport = solve_transport(
            matching_cost(cf[case], cf[~case]), smoothness=0.05, epsilon=0.1,
        )
        # The historical ranking read the float32 coupling saved by the fit.
        transport = transport.astype(np.float32).astype(np.float64)
        weights = (transport / (transport.sum(axis=1, keepdims=True) + 1e-12)).mean(axis=0)
    else:
        transport = relaxed_control_transport(cf[case], cf[~case], penalty=penalty)
        weights = (transport / transport.sum(axis=1, keepdims=True)).mean(axis=0)
    weights /= weights.sum()
    x = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    # These two frozen readouts use expression means on the input scale.
    values = x if target in {"BUB1", "TIMM8A"} else rankdata(x, axis=0) / len(x)
    treated, control = values[case], values[~case]
    scores = treated.mean(axis=0, dtype=np.float64) - weights @ control
    if prior_scale is None:
        return scores

    effective_controls = 1 / np.sum(weights ** 2)
    noise = (treated.var(axis=0, ddof=1) / len(treated)
             + control.var(axis=0, ddof=1) / effective_controls)
    floor = max(float(np.median(noise)) * 1e-6, 1e-12)
    noise = np.maximum(noise, floor)

    def negative_log_likelihood(log_prior_variance):
        total = noise + np.exp(log_prior_variance)
        return np.sum(np.log(total) + scores ** 2 / total) / 2

    upper = max(float(np.max(scores ** 2)), float(noise.max()), floor * 10)
    fit = minimize_scalar(
        negative_log_likelihood, bounds=(np.log(floor), np.log(upper)), method="bounded",
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    prior_variance = np.exp(fit.x) * prior_scale
    return scores * prior_variance / (prior_variance + noise)


def match_pbmc_heldout(estimation, validation, *, output_path, seed=42,
                       max_epochs=None, batch_size=None):
    """Fit on A, then estimate B-stimulated effects using A controls."""
    if not estimation.obs_names.is_unique or not validation.obs_names.is_unique:
        raise ValueError("Each input must have unique cell IDs.")
    if not estimation.obs_names.intersection(validation.obs_names).empty:
        raise ValueError("Estimation and validation cells must be disjoint.")
    if not estimation.var_names.equals(validation.var_names):
        raise ValueError("Estimation and validation genes must have identical order.")

    a_control = estimation.obs["condition"].astype(str).eq("ctrl").to_numpy()
    b_stimulated = validation.obs["condition"].astype(str).eq("stimulated").to_numpy()
    if not a_control.any() or not b_stimulated.any():
        raise ValueError("Estimation controls and validation stimulated cells are required.")
    if "counts" not in estimation.layers or "counts" not in validation.layers:
        raise KeyError("Estimation and validation each require a 'counts' layer.")

    if max_epochs is None:
        max_epochs = TRAINING["pbmc_heldout"]["max_epochs"]
    _, model = fit_background(
        estimation, profile="pbmc_heldout", obs_label="condition", ref_label="ctrl",
        expr_label="stimulated", output_path=output_path,
        max_epochs=max_epochs, batch_size=batch_size, seed=seed,
    )

    def encode(query):
        data = query.copy()
        data.obs["dose"] = 1.0
        data.obs["cpa_condition"] = data.obs["condition"].astype(str).replace(
            {"ctrl": "control"}
        ).astype("category")
        _load_backend().CPA.setup_anndata(
            data, perturbation_key="cpa_condition", control_group="control", dosage_key="dose",
            layer="counts", categorical_covariate_keys=[], is_count_data=True, max_comb_len=1,
        )
        return _extract_latent_array(model.get_latent_representation(data, batch_size=512)).astype(
            np.float32, copy=False
        )

    cost = matching_cost(encode(validation)[b_stimulated], encode(estimation)[a_control])
    transport = solve_transport(cost, method="log", smoothness=0.05, max_iterations=500)
    weights = transport / np.maximum(transport.sum(axis=1, keepdims=True), 1e-15)
    a_expression = prepare_expression_matrix(estimation[a_control], transform="raw")
    b_expression = prepare_expression_matrix(validation[b_stimulated], transform="raw")
    effect = validation[b_stimulated].copy()
    effect.X = (b_expression - weights @ a_expression).astype(np.float32)
    effect.uns["candid_profile"] = "pbmc_heldout"
    effect.uns["candid_epochs"] = max_epochs
    effect.uns["candid_seed"] = seed
    return transport, effect


def run_candid(
    *,
    adata_path: Path,
    out_dir: Path,
    obs_label: str,
    ref_label: str,
    expr_label: str,
    preweight_label: str | None,
    max_epochs: int | None,
    latent_dim: int | None,
    tag: str,
    profile: str = "legacy",
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cf_dir = out_dir / "cf_matrices"
    ite_dir = out_dir / "ite_matrices"
    cf_dir.mkdir(exist_ok=True)
    ite_dir.mkdir(exist_ok=True)

    adata = ad.read_h5ad(adata_path)
    adata.obs_names_make_unique()
    adata.var_names_make_unique()

    preweight = (
        preweight_label if profile != "legacy" or preweight_label in adata.obs else None
    )
    _, transport, effect = fit_and_match(
        adata, profile=profile, obs_label=obs_label,
        ref_label=_coerce_label(ref_label), expr_label=_coerce_label(expr_label),
        output_path=cf_dir / f"CANDID_{tag}_cf.npy", preweight_label=preweight,
        max_epochs=max_epochs, latent_dim=latent_dim,
    )
    effect.uns["method"] = "CANDID"
    effect.uns["source_adata"] = str(adata_path)
    effect.uns["candid_call"] = "learn_background_space + estimate_treatment_effects"

    np.save(out_dir / f"CANDID_{tag}_transport.npy", np.asarray(transport, dtype=np.float32))
    effect.write_h5ad(ite_dir / f"CANDID_{tag}_ite.h5ad", compression="gzip")
