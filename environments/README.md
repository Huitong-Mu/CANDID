# Experiment environments

The core `environment.yml` and `requirements.txt` share their pins with
`pyproject.toml`. scIB 1.1.7 requires pandas >=2 and therefore lives in the
separate evaluation environment; it cannot be installed into the pandas 1.5.3
CPA environment. JAX, Flax, Optax and PyTorch Lightning are pinned to the
installed CPA analysis runtime to prevent current transitive dependencies
from changing the legacy model backend. POT is a core dependency because
AD, PBMC and Replogle call its transport solvers.

```bash
conda env create -f environment.yml
conda activate candid
python -m pip install -e .
python -m pip check
```

For development checks, install `python -m pip install -e '.[dev]'`.
For AD GSEA, clone the core environment and install the dedicated additions:

```bash
conda create --name candid-gsea --clone candid
conda activate candid-gsea
python -m pip install -r environments/gsea.txt
```

CellFlow uses its own JAX runtime. Its environment intentionally resolves the
transitive dependencies of the historical `cellflow-tools==0.0.6` release;
it is an installation recipe, rather than a complete historical lockfile.

```bash
conda env create -f environments/cellflow.yml
conda activate candid-cellflow
python experiments/baselines/CellFlow.py --help
```

For CRADLE-VAE, create `environments/cradle-vae.yml` and supply its upstream
checkout through `--repo-root`. Use commit
`e269dde72944d89e999da57d7a33666fd522bbfa`. The adapter imports the official
modules directly and supplies the simulation data loader. CellOT and
contrastiveVI also require separate environments following their upstream
installation instructions. See [baseline commands](../experiments/baselines/README.md).

## Saved-output evaluation

The separate `evaluation.yml` describes the Python 3.10 CPU analysis runtime.
It uses SciPy 1.15.2 for the scGPT Wilcoxon/auto procedure and a recent AnnData
reader for archived nullable-string indices. Run from the repository root;
this environment evaluates saved outputs and does not install the legacy CPA
training backend. Use the core environment for encoder fitting.

```bash
conda env create -f environments/evaluation.yml
conda activate candid-evaluation
python -m pytest -q
python experiments/scgpt/analyze.py --scores-dir experiments/scgpt/reference --output-dir outputs/scgpt/analysis
```

## scGPT CUDA environment

Use the benchmark's environment setup at the frozen source revision:

```bash
git clone https://github.com/turbine-ai/PerturbSeqPredBenchmark.git /path/to/scgpt_run/refs/PerturbSeqPredBenchmark
git -C /path/to/scgpt_run/refs/PerturbSeqPredBenchmark checkout f8e00aa0b4f7d9e724bb6c12958b717f480cd935
cd /path/to/scgpt_run/refs/PerturbSeqPredBenchmark
git lfs pull
make setup
```

The upstream setup creates the `scgpt_yml` environment. The completed CANDID
run used `cell-gears==0.0.1`, `flash-attn==1.0.4` and an RTX 4090. Flash
Attention and PyTorch Geometric require wheels or builds compatible with
the chosen PyTorch/CUDA versions. Retain the frozen benchmark's installation
instructions and expose one GPU. This is a separate setup recipe; no complete
historical CUDA package lock was available in the supplied experiment files.

Use the CPA interpreter for `fit-cf` and the CUDA interpreter for the scGPT
stages via `experiments/scgpt/run.py --python`. See the
[stage-by-stage workflow](../experiments/scgpt/README.md).

## Validation scope

The release checks cover package construction, source compilation, CPU
transport, metrics, ID alignment and frozen statistical references. They do
not establish that a fresh installation on every platform, external-model
retraining or CUDA fine-tuning will reproduce saved checkpoints. In particular,
the local legacy CPA/JAX environment has an architecture incompatibility on
this Mac; a supported Linux training environment is needed for those runs.
