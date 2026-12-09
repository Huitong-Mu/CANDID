"""Run the Figure 8 stages in an explicit computation workspace."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

SCRIPTS = Path(__file__).resolve().parent
STAGES = (
    "random", "fit-cf", "hard", "baseline-inference", "soft-ot", "audit-soft",
    "soft", "soft-inference", "score", "analyze", "plot",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--python", default=sys.executable, help="Interpreter for this stage's dependencies.")
    args = parser.parse_args()
    root = args.workspace.resolve()
    root.mkdir(parents=True, exist_ok=True)
    for folder in ("step4", "step5/training", "step8/training", "step8/evaluation", "analysis"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["CANDID_SCGPT_WORKSPACE"] = str(root)
    env.setdefault("NUMBA_CACHE_DIR", str(root / "cache/numba"))
    env.setdefault("MPLCONFIGDIR", str(root / "cache/matplotlib"))
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault(name, "2")
    commands = {
        "random": ["random/train.py"],
        "fit-cf": ["hard/fit_match.py"],
        "hard": ["hard/train.py"],
        "baseline-inference": ["inference/baselines.py"],
        "soft-ot": ["soft/transport.py"],
        "audit-soft": ["soft/train.py", "--audit-loader"],
        "soft": ["soft/train.py"],
        "soft-inference": ["inference/soft.py"],
        "score": ["evaluate.py", "--workspace", str(root), "--freeze-distribution"],
        "analyze": ["analyze.py", "--scores-dir", str(root / "step8/evaluation"),
                    "--output-dir", str(root / "analysis")],
        "plot": ["analysis/plot_figure.py"],
    }
    script, *options = commands[args.stage]
    subprocess.run([args.python, str(SCRIPTS / script), *options], env=env, cwd=root, check=True)


if __name__ == "__main__":
    main()
