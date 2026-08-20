"""Compositional perturbation autoencoder baseline."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import scanpy as sc
import torch


def _load_method():
    """Load the baseline backend only when this script is executed."""

    try:
        import cpa as method
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Install cpa-tools to run this baseline.") from exc
    return method


def to_dense(matrix) -> np.ndarray:
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


def setup_condition(
    adata: ad.AnnData,
    *,
    condition_key: str,
    control_label: str,
    backend_key: str = "baseline_condition",
) -> str:
    adata.obs[backend_key] = adata.obs[condition_key].astype(str).copy()
    adata.obs.loc[adata.obs[condition_key].astype(str).eq(str(control_label)), backend_key] = "control"
    adata.obs[backend_key] = adata.obs[backend_key].astype("category")
    return backend_key


def train_or_load_model(
    adata: ad.AnnData,
    *,
    model_dir: Path,
    condition_key: str,
    control_label: str,
    covariate_keys: list[str],
    latent_dim: int = 40,
    max_epochs: int = 400,
) -> Any:
    method = _load_method()
    if model_dir.exists():
        return method.CPA.load(str(model_dir), adata=adata)

    backend_key = setup_condition(
        adata,
        condition_key=condition_key,
        control_label=control_label,
    )
    method.CPA.setup_anndata(
        adata,
        perturbation_key=backend_key,
        control_group="control",
        categorical_covariate_keys=covariate_keys,
        is_count_data=False,
        max_comb_len=1,
    )
    model = method.CPA(
        adata=adata,
        n_latent=latent_dim,
        recon_loss="gauss",
        doser_type="linear",
        n_hidden_encoder=256,
        n_layers_encoder=2,
        n_hidden_decoder=512,
        n_layers_decoder=2,
        variational=True,
        seed=42,
    )
    model.train(
        max_epochs=max_epochs,
        use_gpu=torch.cuda.is_available(),
        batch_size=512,
        plan_kwargs={
            "lr": 1e-4,
            "adv_lr": 1e-4,
            "n_epochs_kl_warmup": 150,
            "reg_adv": 20.0,
            "do_clip_grad": True,
            "gradient_clip_value": 0.5,
        },
        early_stopping_patience=30,
        check_val_every_n_epoch=10,
        save_path=False,
    )
    model.save(str(model_dir), overwrite=True)
    return model


def predict_control_counterfactual(
    model,
    adata: ad.AnnData,
    *,
    condition_key: str,
    control_label: str,
    perturbed_label: str,
) -> ad.AnnData:
    """Predict control-state expression for perturbed cells."""

    perturbed_mask = adata.obs[condition_key].astype(str).eq(str(perturbed_label)).to_numpy()
    query = adata[perturbed_mask].copy()
    query.obs[condition_key] = str(control_label)
    query.obs["baseline_condition"] = "control"
    prediction = model.predict(query)
    predicted_x = to_dense(prediction.X if isinstance(prediction, ad.AnnData) else prediction)
    observed_x = to_dense(adata.X[perturbed_mask])
    ite = ad.AnnData(
        X=(observed_x - predicted_x).astype(np.float32),
        obs=adata.obs.loc[perturbed_mask].copy(),
        var=adata.var.copy(),
    )
    ite.obs_names = adata.obs_names[perturbed_mask]
    ite.uns["method"] = "CPA"
    ite.uns["ITE_definition"] = "observed perturbed expression minus predicted control expression"
    return ite


def run_baseline(
    adata_path: str | Path,
    out_dir: str | Path,
    *,
    condition_key: str = "condition",
    control_label: str = "Control",
    perturbed_label: str = "Disease",
    covariate_keys: list[str] | None = None,
    tag: str = "CPA",
) -> Path:
    data = sc.read_h5ad(str(adata_path))
    data.obs_names_make_unique()
    data.var_names_make_unique()
    sc.pp.scale(data, max_value=10)
    covariates = covariate_keys or []
    for key in covariates:
        data.obs[key] = data.obs[key].astype(str).astype("category")

    out_dir = Path(out_dir)
    model = train_or_load_model(
        data,
        model_dir=out_dir / f"{tag}_model",
        condition_key=condition_key,
        control_label=control_label,
        covariate_keys=covariates,
    )
    ite = predict_control_counterfactual(
        model,
        data,
        condition_key=condition_key,
        control_label=control_label,
        perturbed_label=perturbed_label,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    output_path = out_dir / f"{tag}_ite.h5ad"
    ite.write_h5ad(output_path, compression="gzip")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the compositional autoencoder baseline.")
    parser.add_argument("--adata", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--condition-key", default="condition")
    parser.add_argument("--control-label", default="Control")
    parser.add_argument("--perturbed-label", default="Disease")
    parser.add_argument("--covariate-keys", nargs="*", default=[])
    parser.add_argument("--tag", default="CPA")
    args = parser.parse_args()

    run_baseline(
        args.adata,
        args.out_dir,
        condition_key=args.condition_key,
        control_label=args.control_label,
        perturbed_label=args.perturbed_label,
        covariate_keys=args.covariate_keys,
        tag=args.tag,
    )


if __name__ == "__main__":
    main()
