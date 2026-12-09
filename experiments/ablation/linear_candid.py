"""Ablation 2: Linear-CANDID.

This script uses a simple linear beta-VAE plus a small condition discriminator
while keeping CANDID OT and ITE construction. An optional condition-residual
diagnostic is available but disabled by default and in the reported runs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from candid_wo_adv import (
    DEFAULT_ADATA,
    DEFAULT_CANDID_ROOT,
    DEFAULT_OUT_DIR,
    train_linear_adversarial_vae_and_ot,
)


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
    parser.add_argument("--beta", type=float, default=0.02)
    parser.add_argument("--lambda-adv", type=float, default=0.01)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--adv-lr", type=float, default=1e-4)
    parser.add_argument("--condition-residual-strength", type=float, default=0.0)
    parser.add_argument("--smoothness", type=float, default=1e-4)
    parser.add_argument("--sinkhorn-epsilon", type=float, default=1e-1)
    parser.add_argument("--expression-transform", default="raw")
    parser.add_argument("--ari-rep-n-pcs", type=int, default=15)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    outputs = train_linear_adversarial_vae_and_ot(
        method="Linear-CANDID",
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
        lambda_adv=args.lambda_adv,
        lr=args.lr,
        adv_lr=args.adv_lr,
        condition_residual_strength=args.condition_residual_strength,
        smoothness=args.smoothness,
        sinkhorn_epsilon=args.sinkhorn_epsilon,
        expression_transform=args.expression_transform,
        ari_rep_n_pcs=args.ari_rep_n_pcs,
        enforce_preweight_match=True,
    )
    print(json.dumps(outputs, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
