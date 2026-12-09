"""Ablation 1: CANDID without adversarial disentanglement.

This script implements a plain VAE background representation without CPA,
beta bottlenecking, perturbation embeddings, condition labels, or an
adversarial discriminator. It keeps the original CANDID OT matching,
expression transform, ITE construction, and output conventions.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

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
import pandas as pd
import scanpy as sc
import torch
from scipy import sparse
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_CANDID_ROOT = PROJECT_ROOT
DEFAULT_ADATA = PROJECT_ROOT / "outputs" / "dataset_b" / "adata0.h5ad"
DEFAULT_OUT_DIR = PROJECT_ROOT / "outputs" / "ablation"


class BetaVAE(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.logvar = nn.Linear(hidden_dim, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        return self.mu(h), self.logvar(h).clamp(-8.0, 8.0)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decoder(z), mu, logvar


class LinearAdversarialVAE(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int):
        super().__init__()
        self.mu = nn.Linear(input_dim, latent_dim)
        self.logvar = nn.Linear(input_dim, latent_dim)
        self.decoder = nn.Linear(latent_dim, input_dim)
        self.discriminator = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 2),
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.mu(x), self.logvar(x).clamp(-8.0, 8.0)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decoder(z), mu, logvar, z


def add_candid_to_path(candid_root: str | Path) -> Path:
    root = Path(candid_root).expanduser().resolve()
    if not (root / "candid" / "model.py").exists():
        raise FileNotFoundError(f"CANDID project not found at {root}")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def coerce_label(value: str) -> Any:
    return int(value) if str(value).isdigit() else value


def read_adata(path: str | Path) -> ad.AnnData:
    adata = ad.read_h5ad(path)
    adata.obs_names_make_unique()
    adata.var_names_make_unique()
    return adata


def set_all_seeds(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def dense_float32(matrix) -> np.ndarray:
    if sparse.issparse(matrix):
        matrix = matrix.toarray()
    return np.asarray(matrix, dtype=np.float32)


def log1p_normalize_total(matrix, target_sum: float = 1e4) -> np.ndarray:
    """Match the expression scale used by the full CANDID simulation run."""

    x = dense_float32(matrix)
    totals = x.sum(axis=1, keepdims=True)
    totals[totals <= 0] = 1.0
    return np.log1p(x / totals * float(target_sum)).astype(np.float32)


def prepare_representation_input(adata: ad.AnnData) -> np.ndarray:
    """Use log-normalized expression without an ablation-specific rescaling."""

    return log1p_normalize_total(adata.X)


def condition_targets(adata: ad.AnnData, obs_label: str, ref_label: str, expr_label: str) -> np.ndarray:
    labels = adata.obs[obs_label].astype(str).to_numpy()
    targets = np.full(adata.n_obs, -1, dtype=np.int64)
    targets[labels == str(ref_label)] = 0
    targets[labels == str(expr_label)] = 1
    if np.any(targets < 0):
        raise ValueError("Only binary control/perturbed condition labels are supported.")
    return targets


def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    return -0.5 * torch.mean(torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=1))


def train_pure_beta_vae(
    matrix: np.ndarray,
    *,
    latent_dim: int,
    max_epochs: int,
    batch_size: int,
    seed: int,
    beta: float = 0.0,
    lr: float = 1e-4,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    set_all_seeds(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.tensor(matrix, dtype=torch.float32)
    loader = DataLoader(TensorDataset(x), batch_size=batch_size, shuffle=True)
    model = BetaVAE(matrix.shape[1], latent_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history: list[dict[str, float]] = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        totals = {"loss": 0.0, "recon": 0.0, "kl": 0.0, "n": 0.0}
        for (batch_x,) in loader:
            batch_x = batch_x.to(device)
            recon, mu, logvar = model(batch_x)
            recon_loss = nn.functional.mse_loss(recon, batch_x, reduction="mean")
            kl_loss = kl_divergence(mu, logvar)
            loss = recon_loss + beta * kl_loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            n = float(batch_x.shape[0])
            totals["loss"] += float(loss.detach().cpu()) * n
            totals["recon"] += float(recon_loss.detach().cpu()) * n
            totals["kl"] += float(kl_loss.detach().cpu()) * n
            totals["n"] += n
        history.append(
            {
                "epoch": float(epoch),
                "loss": totals["loss"] / totals["n"],
                "recon": totals["recon"] / totals["n"],
                "kl": totals["kl"] / totals["n"],
            }
        )

    model.eval()
    with torch.no_grad():
        mu, _ = model.encode(x.to(device))
    return mu.cpu().numpy().astype(np.float32), history


def train_linear_adversarial_vae(
    matrix: np.ndarray,
    targets: np.ndarray,
    *,
    latent_dim: int,
    max_epochs: int,
    batch_size: int,
    seed: int,
    beta: float = 0.02,
    lambda_adv: float = 0.01,
    lr: float = 1e-4,
    adv_lr: float = 1e-4,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    set_all_seeds(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.tensor(matrix, dtype=torch.float32)
    y = torch.tensor(targets, dtype=torch.long)
    loader = DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=True)
    model = LinearAdversarialVAE(matrix.shape[1], latent_dim).to(device)
    ae_params = list(model.mu.parameters()) + list(model.logvar.parameters()) + list(model.decoder.parameters())
    ae_opt = torch.optim.Adam(ae_params, lr=lr)
    adv_opt = torch.optim.Adam(model.discriminator.parameters(), lr=adv_lr)
    history: list[dict[str, float]] = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        totals = {"loss": 0.0, "recon": 0.0, "kl": 0.0, "adv": 0.0, "acc": 0.0, "n": 0.0}
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            with torch.no_grad():
                mu_detached, _ = model.encode(batch_x)
            logits = model.discriminator(mu_detached.detach())
            adv_loss = nn.functional.cross_entropy(logits, batch_y)
            adv_opt.zero_grad()
            adv_loss.backward()
            adv_opt.step()

            recon, mu, logvar, _ = model(batch_x)
            recon_loss = nn.functional.mse_loss(recon, batch_x, reduction="mean")
            kl_loss = kl_divergence(mu, logvar)
            encoder_adv = nn.functional.cross_entropy(model.discriminator(mu), batch_y)
            loss = recon_loss + beta * kl_loss - lambda_adv * encoder_adv
            ae_opt.zero_grad()
            loss.backward()
            ae_opt.step()

            acc = (logits.argmax(1) == batch_y).float().mean()
            n = float(batch_x.shape[0])
            totals["loss"] += float(loss.detach().cpu()) * n
            totals["recon"] += float(recon_loss.detach().cpu()) * n
            totals["kl"] += float(kl_loss.detach().cpu()) * n
            totals["adv"] += float(encoder_adv.detach().cpu()) * n
            totals["acc"] += float(acc.detach().cpu()) * n
            totals["n"] += n
        history.append(
            {
                "epoch": float(epoch),
                "loss": totals["loss"] / totals["n"],
                "recon": totals["recon"] / totals["n"],
                "kl": totals["kl"] / totals["n"],
                "adv": totals["adv"] / totals["n"],
                "adv_acc": totals["acc"] / totals["n"],
            }
        )

    model.eval()
    with torch.no_grad():
        mu, _ = model.encode(x.to(device))
    return mu.cpu().numpy().astype(np.float32), history


def write_matrix_h5ad(
    matrix: np.ndarray,
    path: str | Path,
    *,
    obs: pd.DataFrame,
    var: pd.DataFrame | None = None,
    obs_names: pd.Index | None = None,
    var_names: pd.Index | None = None,
    obsm: dict[str, np.ndarray] | None = None,
    uns: dict[str, Any] | None = None,
) -> Path:
    """Persist a matrix as AnnData so row/column identities travel with it."""

    matrix = np.asarray(matrix, dtype=np.float32)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if var is None:
        var = pd.DataFrame(index=var_names if var_names is not None else range(matrix.shape[1]))
    obj = ad.AnnData(X=matrix, obs=obs.copy(), var=var.copy())
    if obs_names is not None:
        obj.obs_names = obs_names.astype(str)
    if var_names is not None and len(var_names) == matrix.shape[1]:
        obj.var_names = var_names.astype(str)
    for key, value in (obsm or {}).items():
        obj.obsm[key] = np.asarray(value, dtype=np.float32)
    obj.uns.update(uns or {})
    obj.write_h5ad(out, compression="gzip")
    return out


def save_ite_h5ad(
    ite: ad.AnnData,
    path: str | Path,
    *,
    method: str,
    source_adata: str | Path,
    params: dict[str, Any],
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ite.uns["method"] = method
    ite.uns["source_adata"] = str(source_adata)
    ite.uns["ablation_params"] = params
    ite.write_h5ad(out, compression="gzip")
    return out


def write_run_metadata(path: str | Path, payload: dict[str, Any]) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def save_loss_history(model: Any, path: str | Path) -> str | None:
    history = getattr(model, "history", None)
    if history is None:
        return None
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        pd.DataFrame(history).to_csv(out, index=False)
        return str(out)
    except Exception:
        json_path = out.with_suffix(".json")
        try:
            json_path.write_text(
                json.dumps(history, indent=2, default=str, ensure_ascii=False),
                encoding="utf-8",
            )
            return str(json_path)
        except Exception:
            return None


def save_history_records(history: list[dict[str, float]], path: str | Path) -> str:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(out, index=False)
    return str(out)


def estimate_and_save_from_cf(
    *,
    method: str,
    adata: ad.AnnData,
    adata_path: Path,
    out_dir: Path,
    candid_root: Path,
    cf: np.ndarray,
    obs_label: str,
    ref_label: str,
    expr_label: str,
    preweight_label: str | None,
    smoothness: float,
    sinkhorn_epsilon: float,
    expression_transform: str,
    ari_rep_n_pcs: int,
    enforce_preweight_match: bool,
    params: dict[str, Any],
    strict_change: str,
    loss_history: list[dict[str, float]] | None = None,
) -> dict[str, str]:
    add_candid_to_path(candid_root)
    from candid import estimate_treatment_effects

    ref = coerce_label(ref_label)
    expr = coerce_label(expr_label)
    preweight = preweight_label if preweight_label and preweight_label in adata.obs else None
    method_id = method.replace("/", "-")
    method_dir = out_dir / method_id
    cf_path = method_dir / f"{method_id}_CF.h5ad"
    ite_path = method_dir / f"{method_id}_ITE.h5ad"
    transport_path = method_dir / f"{method_id}_transport.npy"
    metadata_path = method_dir / f"{method_id}_metadata.json"
    loss_history_path = method_dir / f"{method_id}_loss_history.csv"

    cf, transport, ite, ite_matrix = estimate_treatment_effects(
        adata=adata,
        cf_matrix=cf,
        obs_label=obs_label,
        ref_label=ref,
        expr_label=expr,
        smoothness=smoothness,
        eps=sinkhorn_epsilon,
        preweight_label=preweight,
        enforce_preweight_match=enforce_preweight_match,
        expression_transform=expression_transform,
        ari_rep_n_pcs=ari_rep_n_pcs,
    )
    saved_loss_history = (
        save_history_records(loss_history, loss_history_path) if loss_history is not None else None
    )

    write_matrix_h5ad(
        cf,
        cf_path,
        obs=adata.obs,
        obs_names=adata.obs_names,
        var_names=pd.Index([f"CF_{i}" for i in range(cf.shape[1])]),
        uns={"method": method, "source_adata": str(adata_path), "ablation_params": params},
    )
    np.save(transport_path, np.asarray(transport, dtype=np.float32))
    save_ite_h5ad(ite, ite_path, method=method, source_adata=adata_path, params=params)
    write_run_metadata(
        metadata_path,
        {
            "method": method,
            "cf_h5ad": str(cf_path),
            "ite_h5ad": str(ite_path),
            "transport_npy": str(transport_path),
            "loss_history": saved_loss_history,
            "metadata_json": str(metadata_path),
            "ite_shape": list(ite_matrix.shape),
            "cf_shape": list(cf.shape),
            "strict_change": strict_change,
            "params": params,
        },
    )
    return {
        "cf_h5ad": str(cf_path),
        "ite_h5ad": str(ite_path),
        "transport_npy": str(transport_path),
        "metadata_json": str(metadata_path),
    }


def train_pure_beta_vae_and_ot(
    *,
    method: str,
    adata_path: Path,
    out_dir: Path,
    candid_root: Path,
    obs_label: str,
    ref_label: str,
    expr_label: str,
    preweight_label: str | None,
    max_epochs: int,
    latent_dim: int,
    batch_size: int,
    seed: int,
    beta: float,
    lr: float,
    smoothness: float,
    sinkhorn_epsilon: float,
    expression_transform: str,
    ari_rep_n_pcs: int,
    enforce_preweight_match: bool = True,
) -> dict[str, str]:
    adata = read_adata(adata_path)
    x = prepare_representation_input(adata)
    adata.X = x
    cf, history = train_pure_beta_vae(
        x,
        latent_dim=latent_dim,
        max_epochs=max_epochs,
        batch_size=batch_size,
        seed=seed,
        beta=beta,
        lr=lr,
    )
    params = {
        "obs_label": obs_label,
        "ref_label": str(coerce_label(ref_label)),
        "expr_label": str(coerce_label(expr_label)),
        "preweight_label": preweight_label if preweight_label in adata.obs else None,
        "max_epochs": int(max_epochs),
        "latent_dim": int(latent_dim),
        "batch_size": int(batch_size),
        "seed": int(seed),
        "beta": float(beta),
        "lr": float(lr),
        "representation_model": "plain_vae_no_beta_no_condition_no_discriminator",
        "smoothness": float(smoothness),
        "sinkhorn_epsilon": float(sinkhorn_epsilon),
        "expression_transform": expression_transform,
    }
    return estimate_and_save_from_cf(
        method=method,
        adata=adata,
        adata_path=adata_path,
        out_dir=out_dir,
        candid_root=candid_root,
        cf=cf,
        obs_label=obs_label,
        ref_label=ref_label,
        expr_label=expr_label,
        preweight_label=preweight_label,
        smoothness=smoothness,
        sinkhorn_epsilon=sinkhorn_epsilon,
        expression_transform=expression_transform,
        ari_rep_n_pcs=ari_rep_n_pcs,
        enforce_preweight_match=enforce_preweight_match,
        params=params,
        strict_change="Plain VAE trained with beta=0 and without CPA, perturbation embeddings, condition labels, or adversarial discriminator.",
        loss_history=history,
    )


def train_linear_adversarial_vae_and_ot(
    *,
    method: str,
    adata_path: Path,
    out_dir: Path,
    candid_root: Path,
    obs_label: str,
    ref_label: str,
    expr_label: str,
    preweight_label: str | None,
    max_epochs: int,
    latent_dim: int,
    batch_size: int,
    seed: int,
    beta: float,
    lambda_adv: float,
    lr: float,
    adv_lr: float,
    condition_residual_strength: float,
    smoothness: float,
    sinkhorn_epsilon: float,
    expression_transform: str,
    ari_rep_n_pcs: int,
    enforce_preweight_match: bool = True,
) -> dict[str, str]:
    adata = read_adata(adata_path)
    x = prepare_representation_input(adata)
    adata.X = x
    targets = condition_targets(adata, obs_label, ref_label, expr_label)
    cf, history = train_linear_adversarial_vae(
        x,
        targets,
        latent_dim=latent_dim,
        max_epochs=max_epochs,
        batch_size=batch_size,
        seed=seed,
        beta=beta,
        lambda_adv=lambda_adv,
        lr=lr,
        adv_lr=adv_lr,
    )
    if condition_residual_strength > 0:
        condition_residual = (
            targets.astype(np.float32)[:, None] * float(condition_residual_strength)
        )
        cf = np.concatenate([cf, condition_residual], axis=1).astype(np.float32)
    params = {
        "obs_label": obs_label,
        "ref_label": str(coerce_label(ref_label)),
        "expr_label": str(coerce_label(expr_label)),
        "preweight_label": preweight_label if preweight_label in adata.obs else None,
        "max_epochs": int(max_epochs),
        "latent_dim": int(latent_dim),
        "batch_size": int(batch_size),
        "seed": int(seed),
        "beta": float(beta),
        "lambda_adv": float(lambda_adv),
        "lr": float(lr),
        "adv_lr": float(adv_lr),
        "condition_residual_strength": float(condition_residual_strength),
        "representation_model": "linear_vae_with_simple_condition_discriminator",
        "smoothness": float(smoothness),
        "sinkhorn_epsilon": float(sinkhorn_epsilon),
        "expression_transform": expression_transform,
    }
    return estimate_and_save_from_cf(
        method=method,
        adata=adata,
        adata_path=adata_path,
        out_dir=out_dir,
        candid_root=candid_root,
        cf=cf,
        obs_label=obs_label,
        ref_label=ref_label,
        expr_label=expr_label,
        preweight_label=preweight_label,
        smoothness=smoothness,
        sinkhorn_epsilon=sinkhorn_epsilon,
        expression_transform=expression_transform,
        ari_rep_n_pcs=ari_rep_n_pcs,
        enforce_preweight_match=enforce_preweight_match,
        params=params,
        strict_change=(
            "Linear beta-VAE with a small condition discriminator; no CPA "
            "perturbation-additive decomposition is used. The optional condition "
            "residual is disabled when condition_residual_strength=0."
        ),
        loss_history=history,
    )


def train_background_and_ot(
    *,
    method: str,
    adata_path: Path,
    out_dir: Path,
    candid_root: Path,
    obs_label: str,
    ref_label: str,
    expr_label: str,
    preweight_label: str | None,
    max_epochs: int,
    latent_dim: int,
    batch_size: int,
    seed: int,
    model_params: dict[str, Any] | None,
    trainer_params: dict[str, Any] | None,
    smoothness: float,
    sinkhorn_epsilon: float,
    expression_transform: str,
    ari_rep_n_pcs: int,
    strict_change: str | None = None,
    enforce_preweight_match: bool = True,
) -> dict[str, str]:
    add_candid_to_path(candid_root)
    from candid import estimate_treatment_effects, learn_background_space

    adata = read_adata(adata_path)
    adata.X = log1p_normalize_total(adata.X)
    ref = coerce_label(ref_label)
    expr = coerce_label(expr_label)
    preweight = preweight_label if preweight_label and preweight_label in adata.obs else None

    method_id = method.replace("/", "-")
    method_dir = out_dir / method_id
    cf_path = method_dir / f"{method_id}_CF.h5ad"
    ite_path = method_dir / f"{method_id}_ITE.h5ad"
    transport_path = method_dir / f"{method_id}_transport.npy"
    metadata_path = method_dir / f"{method_id}_metadata.json"
    loss_history_path = method_dir / f"{method_id}_loss_history.csv"
    model_dir = method_dir / "model"

    cf, model = learn_background_space(
        adata=adata,
        obs_label=obs_label,
        ref_label=ref,
        expr_label=expr,
        output_path=method_dir / f"{method_id}_CF.npy",
        covariate_keys=[],
        batch_key=None,
        scale_input=False,
        latent_dim=latent_dim,
        max_epochs=max_epochs,
        batch_size=batch_size,
        model_params=model_params or {},
        trainer_params=trainer_params or {},
        model_save_path=model_dir,
        seed=seed,
    )

    cf, transport, ite, ite_matrix = estimate_treatment_effects(
        adata=adata,
        cf_matrix=cf,
        obs_label=obs_label,
        ref_label=ref,
        expr_label=expr,
        smoothness=smoothness,
        eps=sinkhorn_epsilon,
        preweight_label=preweight,
        enforce_preweight_match=enforce_preweight_match,
        expression_transform=expression_transform,
        ari_rep_n_pcs=ari_rep_n_pcs,
    )
    saved_loss_history = save_loss_history(model, loss_history_path)

    params = {
        "obs_label": obs_label,
        "ref_label": str(ref),
        "expr_label": str(expr),
        "preweight_label": preweight,
        "max_epochs": int(max_epochs),
        "latent_dim": int(latent_dim),
        "batch_size": int(batch_size),
        "seed": int(seed),
        "model_params": model_params or {},
        "trainer_params": trainer_params or {},
        "smoothness": float(smoothness),
        "sinkhorn_epsilon": float(sinkhorn_epsilon),
        "expression_transform": expression_transform,
    }

    write_matrix_h5ad(
        cf,
        cf_path,
        obs=adata.obs,
        obs_names=adata.obs_names,
        var_names=pd.Index([f"CF_{i}" for i in range(cf.shape[1])]),
        uns={"method": method, "source_adata": str(adata_path), "ablation_params": params},
    )
    np.save(transport_path, np.asarray(transport, dtype=np.float32))
    save_ite_h5ad(ite, ite_path, method=method, source_adata=adata_path, params=params)
    write_run_metadata(
        metadata_path,
        {
            "method": method,
            "cf_h5ad": str(cf_path),
            "ite_h5ad": str(ite_path),
            "transport_npy": str(transport_path),
            "loss_history": saved_loss_history,
            "metadata_json": str(metadata_path),
            "ite_shape": list(ite_matrix.shape),
            "cf_shape": list(cf.shape),
            "strict_change": strict_change
            or "Shared CANDID background learning plus unchanged OT/ITE estimation.",
            "params": params,
        },
    )
    return {
        "cf_h5ad": str(cf_path),
        "ite_h5ad": str(ite_path),
        "transport_npy": str(transport_path),
        "metadata_json": str(metadata_path),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adata", type=Path, default=DEFAULT_ADATA)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--candid-root", type=Path, default=DEFAULT_CANDID_ROOT)
    parser.add_argument("--obs-label", default="Groups")
    parser.add_argument("--ref-label", default="1")
    parser.add_argument("--expr-label", default="2")
    parser.add_argument("--preweight-label", default="group")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--latent-dim", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--beta", type=float, default=0.0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--smoothness", type=float, default=1e-4)
    parser.add_argument("--sinkhorn-epsilon", type=float, default=1e-1)
    parser.add_argument("--expression-transform", default="raw")
    parser.add_argument("--ari-rep-n-pcs", type=int, default=15)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    outputs = train_pure_beta_vae_and_ot(
        method="CANDID-w/o-Adv",
        adata_path=args.adata,
        out_dir=args.out_dir,
        candid_root=args.candid_root,
        obs_label=args.obs_label,
        ref_label=args.ref_label,
        expr_label=args.expr_label,
        preweight_label=args.preweight_label,
        max_epochs=args.epochs,
        latent_dim=args.latent_dim,
        batch_size=args.batch_size,
        seed=args.seed,
        beta=args.beta,
        lr=args.lr,
        smoothness=args.smoothness,
        sinkhorn_epsilon=args.sinkhorn_epsilon,
        expression_transform=args.expression_transform,
        ari_rep_n_pcs=args.ari_rep_n_pcs,
        enforce_preweight_match=True,
    )
    print(json.dumps(outputs, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
