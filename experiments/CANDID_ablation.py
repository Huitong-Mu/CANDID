"""Run the five component variants used for Supplementary Figure S3."""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).with_name("ablation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adata", type=Path, required=True)
    parser.add_argument("--out-dir", "--out_dir", type=Path, default=ROOT / "outputs/ablation")
    parser.add_argument("--full-cf", "--full_cf", type=Path, required=True)
    parser.add_argument("--full-ite", type=Path, required=True, help="Saved final Full-model ITE for this dataset.")
    parser.add_argument("--methods", nargs="+", choices=["full", "wo_adv", "linear", "nn", "no_match"],
                        default=["full", "wo_adv", "linear", "nn", "no_match"])
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--latent-dim", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--condition-residual-strength", type=float, default=0.0,
                        help="Use 0.5 only for the separate Table S5 Linear CF retraining.")
    args = parser.parse_args()
    for path in (args.adata, args.full_cf, args.full_ite):
        if not path.is_file():
            parser.error(f"Input does not exist: {path}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if "full" in args.methods:
        target = args.out_dir / "CANDID-Full/CANDID-Full_ITE.h5ad"
        target.parent.mkdir(exist_ok=True)
        if args.full_ite.resolve() != target.resolve():
            shutil.copy2(args.full_ite, target)
    shared = ["--adata", str(args.adata.resolve()), "--out-dir", str(args.out_dir.resolve()),
              "--candid-root", str(ROOT)]
    for method, script in [("wo_adv", "candid_wo_adv.py"), ("linear", "linear_candid.py")]:
        if method in args.methods:
            options = ["--epochs", str(args.epochs), "--latent-dim", str(args.latent_dim),
                       "--batch-size", str(args.batch_size), "--seed", str(args.seed)]
            if method == "linear":
                options += ["--condition-residual-strength", str(args.condition_residual_strength)]
            subprocess.run([sys.executable, str(SCRIPTS / script), *shared, *options], check=True)
    matching = set(args.methods).intersection({"nn", "no_match"})
    if matching:
        mode = "both" if len(matching) == 2 else "nn" if "nn" in matching else "no-match"
        subprocess.run([sys.executable, str(SCRIPTS / "candid_nn.py"), *shared[:-2],
                        "--full-cf", str(args.full_cf.resolve()), "--mode", mode], check=True)


if __name__ == "__main__":
    main()
