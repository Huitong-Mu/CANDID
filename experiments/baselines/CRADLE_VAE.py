#!/usr/bin/env python
"""Train the official CRADLE-VAE modules and export cell-level ITEs.

The upstream repository assumes Linux/CUDA/RAPIDS and its four published data
modules.  This runner keeps the upstream model, guide, and counterfactual ELBO
unchanged, and supplies only a CPU-compatible adapter for the local simulated
AnnData files.
"""

import argparse
import json
import os
import random
import sys
import types
from pathlib import Path

os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
os.environ.setdefault("NUMBA_CACHE_DIR", "/private/tmp/cradle-vae-numba-cache")
os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/cradle-vae-mpl-cache")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "True")

import anndata as ad
import numpy as np
import torch
from scipy import sparse
from torch.utils.data import DataLoader, TensorDataset


def dense_float32(matrix):
    if sparse.issparse(matrix):
        matrix = matrix.toarray()
    return np.asarray(matrix, dtype=np.float32)


def log1p_normalize_total(matrix, target_sum=1e4):
    matrix = np.asarray(matrix, dtype=np.float32)
    totals = matrix.sum(axis=1, keepdims=True)
    totals[totals <= 0] = 1.0
    return np.log1p(matrix / totals * float(target_sum)).astype(np.float32)


def artifact_labels(counts):
    """CRADLE-style QC failure proxy available for synthetic gene names.

    The paper uses low UMI/gene-count flags plus gene-name-dependent flags for
    mitochondrial, ribosomal, haemoglobin, and doublet effects.  Synthetic gene
    names do not encode those categories, so the adapter uses the two applicable
    robust-MAD criteria and guarantees a non-empty failed-QC class.
    """

    library_size = counts.sum(axis=1)
    detected = (counts > 0).sum(axis=1)
    failed = np.zeros(counts.shape[0], dtype=bool)
    thresholds = {}
    for name, values in (("library_size", library_size), ("detected_genes", detected)):
        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median)))
        threshold = median - 3.0 * mad
        failed |= values < threshold
        thresholds[name] = {"median": median, "mad": mad, "lower_3mad": threshold}
    minimum_failures = max(20, int(np.ceil(0.01 * counts.shape[0])))
    if int(failed.sum()) < minimum_failures:
        failed[np.argsort(detected)[:minimum_failures]] = True
    return failed.astype(np.float32)[:, None], thresholds


def paired_artifact_counterfactuals(counts, treatment, qc):
    """Match the official adapter's same-treatment failed-QC median pairing."""

    paired = np.zeros_like(counts, dtype=np.float32)
    failed = qc[:, 0].astype(bool)
    for dose in np.unique(treatment[:, 0]):
        same_treatment = treatment[:, 0] == dose
        candidates = np.flatnonzero(same_treatment & failed)
        if not len(candidates):
            candidates = np.flatnonzero(failed)
        if len(candidates):
            paired[same_treatment] = np.median(counts[candidates], axis=0)
    return paired


def posterior_globals(guide):
    mask = torch.sigmoid(guide.param_dict["q_mask_logits"]).unsqueeze(0)
    dists, _ = guide(condition_values={"mask": mask}, n_particles=1)
    embedding = dists["q_E"].mean
    qc_embedding = dists["q_qc_E"].mean
    return mask, embedding, qc_embedding


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adata", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--latent-dim", type=int, default=40)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, args.threads))

    source_path = Path(args.adata).resolve()
    repo_root = Path(args.repo_root).resolve()
    output_dir = Path(args.out_dir).resolve() / "Cradle-VAE"
    output = output_dir / f"{source_path.stem}_ite.h5ad"
    checkpoint = output_dir / f"{source_path.stem}_model.pt"
    run_json = output_dir / f"{source_path.stem}_run.json"
    if output.exists() and not args.force:
        print(f"skip existing {source_path.stem}", flush=True)
        return

    # Upstream package initializers import optional GPU-only evaluation helpers.
    # They are not used by this CPU runner; lightweight stubs allow importing the
    # official model stack without changing the cloned repository.
    for optional_module in ("parmap", "rapids_singlecell", "cupy"):
        sys.modules.setdefault(optional_module, types.ModuleType(optional_module))
    sys.path.insert(0, str(repo_root))
    from cradle_vae.models.cradle_vae.guides.correlated_normal_guide import (
        cradle_vae_CorrelatedNormalGuide,
    )
    from cradle_vae.models.cradle_vae.loss_module import cradle_vae_ELBOLossModule
    from cradle_vae.models.cradle_vae.model import cradle_vae_Model

    data = ad.read_h5ad(source_path)
    data.obs_names_make_unique()
    data.var_names_make_unique()
    counts = dense_float32(data.X)
    condition = data.obs["Groups"].astype(str).to_numpy()
    treatment = condition.astype(str) == "2"
    dosage = treatment.astype(np.float32)[:, None]
    qc, qc_thresholds = artifact_labels(counts)
    cf_counts = paired_artifact_counterfactuals(counts, dosage, qc)
    library_size = counts.sum(axis=1).astype(np.float32)
    library_size[library_size <= 0] = 1.0

    x = torch.from_numpy(counts)
    d = torch.from_numpy(dosage)
    q = torch.from_numpy(qc)
    cf_x = torch.from_numpy(cf_counts)
    lib = torch.from_numpy(library_size)
    log_x = torch.log1p(x)

    # The official guide expects these four fields; a namespace is sufficient
    # because the normalization module consumes attributes, not the class type.
    normalization = types.SimpleNamespace(
        x_mean=x.mean(0),
        x_std=x.std(0).clamp_min(1e-4),
        log_x_mean=log_x.mean(0),
        log_x_std=log_x.std(0).clamp_min(1e-4),
    )
    model = cradle_vae_Model(
        n_latent=args.latent_dim,
        n_treatments=1,
        n_phenos=data.n_vars,
        n_qc=1,
        mask_prior_prob=0.01,
        embedding_prior_scale=1.0,
        likelihood_key="library_nb",
        decoder_n_layers=1,
        decoder_n_hidden=args.hidden_dim,
        sum_mode=False,
    )
    guide = cradle_vae_CorrelatedNormalGuide(
        n_latent=args.latent_dim,
        n_treatments=1,
        n_phenos=data.n_vars,
        n_qc=1,
        basal_encoder_n_layers=1,
        basal_encoder_n_hidden=args.hidden_dim,
        basal_encoder_input_normalization="log_standardize",
        embedding_encoder_n_layers=4,
        embedding_encoder_n_hidden=args.hidden_dim,
        x_normalization_stats=normalization,
        mean_field_encoder=False,
    )
    loss_module = cradle_vae_ELBOLossModule(
        model=model,
        guide=guide,
        pos_weight=float((1.0 - qc.mean()).item()),
        beta=args.beta,
    )
    optimizer = torch.optim.Adam(loss_module.parameters(), lr=args.lr, weight_decay=1e-6)
    loader = DataLoader(
        TensorDataset(x, d, q, cf_x, lib),
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    d_counts = d.sum(0).clamp_min(1.0)
    qc_counts = q.sum(0).clamp_min(1.0)

    loss_history = []
    loss_module.train()
    for epoch in range(args.epochs):
        batch_losses = []
        for batch_x, batch_d, batch_q, batch_cf, batch_lib in loader:
            optimizer.zero_grad(set_to_none=True)
            loss, _ = loss_module.loss(
                X=batch_x,
                D=batch_d,
                D_obs_counts=d_counts,
                qc=batch_q,
                qc_obs_counts=qc_counts,
                cfX=batch_cf,
                condition_values={"library_size": batch_lib},
                n_particles=1,
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite CRADLE-VAE loss at epoch {epoch + 1}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(loss_module.parameters(), 100.0)
            optimizer.step()
            batch_losses.append(float(loss.detach()))
        epoch_loss = float(np.mean(batch_losses))
        loss_history.append(epoch_loss)
        print(f"epoch={epoch + 1:03d} loss={epoch_loss:.5f}", flush=True)

    model.eval()
    guide.eval()
    treated_indices = np.flatnonzero(treatment)
    predictions = []
    with torch.no_grad():
        mask, embedding, qc_embedding = posterior_globals(guide)
        for start in range(0, len(treated_indices), args.batch_size):
            idx = treated_indices[start : start + args.batch_size]
            bx, bd, bq, blib = x[idx], d[idx], q[idx], lib[idx]
            globals_ = {"mask": mask, "E": embedding, "qc_E": qc_embedding}
            z_dists, _ = guide(
                X=bx,
                D=bd,
                qc=bq,
                condition_values=globals_,
                n_particles=1,
            )
            z_basal = z_dists["q_z_basal"].mean
            common = {
                **globals_,
                "z_basal": z_basal,
                "library_size": blib,
            }
            quality_placeholder = torch.zeros((len(idx), 1), dtype=torch.float32)
            control_dists, _ = model(
                D=torch.zeros((len(idx), 1)),
                qc=quality_placeholder,
                condition_values=common,
                n_particles=1,
            )
            control_mean = control_dists["p_x_good"].mean.squeeze(0).cpu().numpy()
            predictions.append(
                log1p_normalize_total(counts[idx]) - log1p_normalize_total(control_mean)
            )
    ite = np.concatenate(predictions, axis=0).astype(np.float32)

    metadata = {
        "epochs": int(args.epochs),
        "latent_dim": int(args.latent_dim),
        "hidden_dim": int(args.hidden_dim),
        "batch_size": int(args.batch_size),
        "learning_rate": float(args.lr),
        "beta": float(args.beta),
        "n_particles": 1,
        "seed": int(args.seed),
        "qc_failed_cells": int(qc.sum()),
        "qc_thresholds": qc_thresholds,
        "official_repo": "https://github.com/dmis-lab/CRADLE-VAE",
        "official_commit": "e269dde72944d89e999da57d7a33666fd522bbfa",
        "cpu_adapter": "official model/guide/counterfactual ELBO; local AnnData/QC/inference only",
    }
    result = ad.AnnData(
        X=ite,
        obs=data.obs.iloc[treated_indices].copy(),
        var=data.var.copy(),
    )
    result.obs_names = data.obs_names[treated_indices]
    result.uns["method"] = "Cradle-VAE"
    result.uns["ITE_definition"] = "observed treated factual - posterior-basal model E[X|D=0,good]"
    result.uns["evaluation_scale"] = "log1p_normalize_total_1e4"
    result.uns["run_parameters"] = metadata
    output_dir.mkdir(parents=True, exist_ok=True)
    result.write_h5ad(output, compression="gzip")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "guide_state_dict": guide.state_dict(),
            "run_parameters": metadata,
            "var_names": data.var_names.to_list(),
        },
        checkpoint,
    )
    metadata["loss_history"] = loss_history
    with run_json.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)
    print(f"saved Cradle-VAE ITE for {source_path.stem}: {output}", flush=True)


if __name__ == "__main__":
    main()
