"""Run CANDID on one simulated perturbation AnnData file."""

from __future__ import annotations

import argparse
from pathlib import Path

from CANDID_runner import run_candid


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adata", required=True, help="Input simulated .h5ad file.")
    parser.add_argument("--out-dir", required=True, help="Output directory.")
    parser.add_argument("--obs-label", default="Groups")
    parser.add_argument("--ref-label", default="1")
    parser.add_argument("--expr-label", default="2")
    parser.add_argument("--preweight-label", default="group")
    parser.add_argument(
        "--profile", default="simulation_a",
        choices=("simulation_a", "simulation_a_200", "simulation_b", "legacy"),
        help="Dataset A, historical 200-epoch Dataset A variant, Dataset B core, or previous GitHub demo.",
    )
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--latent-dim", type=int, default=40)
    args = parser.parse_args()

    run_candid(
        adata_path=Path(args.adata),
        out_dir=Path(args.out_dir),
        obs_label=args.obs_label,
        ref_label=args.ref_label,
        expr_label=args.expr_label,
        preweight_label=args.preweight_label,
        max_epochs=args.epochs,
        latent_dim=args.latent_dim,
        tag=Path(args.adata).stem,
        profile=args.profile,
    )


if __name__ == "__main__":
    main()
