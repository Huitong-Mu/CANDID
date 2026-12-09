"""Run CANDID on one simulated perturbation AnnData file."""

from __future__ import annotations

import argparse
from pathlib import Path

from CANDID_runner import run_candid
from evaluation import evaluate_ite_table


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adata", type=Path, required=True, help="Input simulated .h5ad file.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory.")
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
    parser.add_argument("--response-key", default="Response_state")
    parser.add_argument(
        "--skip-evaluation", action="store_true",
        help="Skip Dataset A ARI/NMI evaluation for inputs without response-state labels.",
    )
    args = parser.parse_args()

    tag = args.adata.stem
    run_candid(
        adata_path=args.adata,
        out_dir=args.out_dir,
        obs_label=args.obs_label,
        ref_label=args.ref_label,
        expr_label=args.expr_label,
        preweight_label=args.preweight_label,
        max_epochs=args.epochs,
        latent_dim=args.latent_dim,
        tag=tag,
        profile=args.profile,
    )
    if args.profile in {"simulation_a", "simulation_a_200"} and not args.skip_evaluation:
        ite_path = args.out_dir / "ite_matrices" / f"CANDID_{tag}_ite.h5ad"
        scores = evaluate_ite_table(
            {"CANDID": ite_path}, args.adata, condition_key=args.obs_label,
            perturbed_label=args.expr_label, response_key=args.response_key,
        )
        scores.to_csv(args.out_dir / "ITE_ARI_NMI_results.csv", index=False)


if __name__ == "__main__":
    main()
