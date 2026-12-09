# CANDID

**CANDID: nonlinear counterfactual representation learning for cell-specific perturbation-response discovery**

Software version **1.1.0**. CANDID learns a perturbation-depleted confounding-factor
(CF) representation, matches perturbed cells to controls by optimal transport,
and estimates cell-specific effects by subtracting the weighted counterfactual
control expression. Historical scripts use `ITE` for these effect matrices.

## Install and check

Use Python 3.9–3.10 for the legacy CPA model runtime.

```bash
git clone https://github.com/Huitong-Mu/CANDID.git
cd CANDID
conda env create -f environment.yml
conda activate candid
python -m pip install -e '.[dev]'
python -m pip check
python -m pytest -q
```

Alternatively, install `requirements.txt` in a clean compatible Python
environment, then `python -m pip install -e .`. Model-backend transitive
versions are pinned along with the direct dependencies. The core environment,
saved-output evaluation, CellFlow, CRADLE-VAE, AD GSEA and scGPT setup are documented separately in
[environments](environments/README.md). scGPT requires a compatible CUDA runtime.

The bundled test input has 5,000 cells and 1,500 genes. Verify its checksum:

```bash
python data/download_test_data.py
python examples/run_test_dataset.py --adata data/test/adata14.h5ad --out-dir outputs/quickstart --epochs 1
```

The one-epoch command checks execution. Use the experiment profiles below for
manuscript analyses. The experiment runners export CF coordinates, an OT coupling and
cell-specific effects. The quick-start script additionally saves counterfactual
expression; output filenames are reported by the entrypoint. Large data, weights and generated outputs are
excluded from Git. Data access and required annotations are in
[data/README.md](data/README.md).

## Experiments

Settings are specific to each experiment. [Training and figure provenance](experiments/figure_provenance.md)
records how the manuscript's input artifacts were traced to training profiles,
OT variants and expression scales. That record also identifies source
limitations where exact historical checkpoints or processing steps are needed.
The repository provides model and analysis workflows. A consolidated manuscript
plotting/notebook collection is outside this release.

### Simulation Dataset A, including stability

```bash
python experiments/CANDID_simulation.py --adata data/test/adata14.h5ad --out-dir outputs/simulation_a
python experiments/evaluation.py --adata data/test/adata14.h5ad --ite outputs/simulation_a/ite_matrices/CANDID_adata14_ite.h5ad --out outputs/simulation_a/scores.csv
```

The primary `simulation_a` profile uses a three-layer encoder, 40 latent
coordinates, at most 300 epochs, batch 256 and learning rate 0.0005. Figure
4A/B evaluation uses feature standardization, PCA up to 15 dimensions, a second
standardization, K-means with fixed k=4 and n_init=50, and minimum-normalized
NMI. Ground-truth response labels enter scoring only. Repeat
`--model-ite MODEL FILE` in `evaluation.py` to evaluate multiple methods.

The original 15-dataset generator and `simulation_settings.csv` remain in
`data/simulation/`. Stability belongs to Dataset A and uses datasets 0, 5, 8,
12 and 14:

```bash
python experiments/CANDID_simulation.py --stability --train-selected --data-dir /path/to/ScsimBenchmarkData --out-dir outputs/simulation_a/stability_models
python experiments/CANDID_simulation.py --stability --data-dir /path/to/ScsimBenchmarkData --cf-dir /path/to/cf_matrices --ite-dir /path/to/ite_matrices --out-dir outputs/simulation_a/stability
```

The historical stability evaluation has its own k=2–8 ARI selection and
arithmetic NMI protocol. See [Dataset A stability](experiments/simulation_a/README.md)
for the required baseline files and saved reference results.

### Paired simulation Dataset B

```bash
python data/simulation/generate_dataset_b.py --output-dir outputs/dataset_b
python experiments/CANDID_simulation.py --adata outputs/dataset_b/adata0.h5ad --profile simulation_b --skip-evaluation --out-dir outputs/dataset_b_core/adata0
python experiments/evaluate_dataset_b.py --data-dir outputs/dataset_b --predictions-dir outputs/dataset_b_predictions --output-dir outputs/dataset_b_metrics
```

Generation uses seeds 0–9 and exports factual counts and paired latent
potential outcomes. `simulation_b` produces core effects. The final manuscript
CANDID effects additionally used the observed-only split-half stability
calibration described in [provenance](experiments/figure_provenance.md).
Evaluation expects final CP10K-log effect files at
`<predictions-dir>/<method>/adata<seed>_ite.h5ad`, with original cell and gene IDs.
It reports RMSE, mean per-cell cosine, per-seed values, mean, sample SD and SEM,
and paired exact Wilcoxon tests with Holm correction within each metric.
[Data and reference scores](data/README.md#dataset-b-for-figure-4cd).

### Baselines and component ablations

[Baseline entrypoints](experiments/baselines/README.md) cover CINEMA-OT, CellOT,
contrastiveVI, CPA, CellFlow, CRADLE-VAE, random pairing, distribution pairing
and cell-type-stratified mean difference. The three simple baselines run with:

```bash
python experiments/baselines/pairing.py --adata outputs/dataset_b/adata0.h5ad --out-dir outputs/dataset_b_predictions
```

All five component variants are retained: Full, w/o-Adv, Linear, NN and
NoMatch. Supply the final Full effect and its CF representation:

```bash
python experiments/CANDID_ablation.py --adata data/test/adata14.h5ad --full-cf outputs/simulation_a/cf_matrices/CANDID_adata14_cf.npy --full-ite outputs/simulation_a/ite_matrices/CANDID_adata14_ite.h5ad --out-dir outputs/ablation/adata14
python experiments/evaluate_ablation.py --dataset a --data data/test/adata14.h5ad --predictions outputs/ablation/adata14 --out-dir outputs/ablation_scores_a
```

CF metrics requiring scIB run in `environments/evaluation.yml`; scIB 1.1.7
requires pandas >=2 and is isolated from the legacy CPA runtime.

Dataset B uses the same driver for each realization, then
`evaluate_ablation.py --dataset b`. [Ablation settings](experiments/ablation/README.md)
record the separate Linear CF source used in Table S5.

### Alzheimer disease

```bash
python experiments/CANDID_AD.py --adata data/alzheimer_cinemaot_exact.h5ad --out-dir outputs/ad
python experiments/CANDID_AD.py --adata data/alzheimer_cinemaot_exact.h5ad --out-dir outputs/ad --skip-main-run --run-spp1-pool-loo --full-ite outputs/ad/ite_matrices/CANDID_AD_ite.h5ad
python experiments/ad_gsea/run_ad_candid_gsea.py --ite outputs/ad/ite_matrices/CANDID_AD_ite.h5ad --output-dir outputs/ad_gsea --gene-set-dir experiments/ad_gsea/gene_sets
```

The processed expression scale is preserved. Main AD matching uses cell-type
blocks with log-Sinkhorn and the original within-type smoothing. Six pooled
libraries are omitted in turn for SPP1 sensitivity analysis. GSEA uses
cell-type-specific pool-balanced rankings, historical Hallmark, Reactome and
GO BP sets, NES/FDR and leading-edge genes. See [AD analysis](experiments/ad_gsea/README.md).

### IFN-β PBMC

```bash
python experiments/CANDID_PBMC.py --adata data/kang_normalized_hvg.h5ad --out-dir outputs/pbmc
python experiments/CANDID_PBMC.py --adata data/kang_normalized_hvg.h5ad --out-dir outputs/pbmc_validation --skip-main-run --run-ifn-validation
```

The pooled workflow is retained. Strict validation fits on A, estimates
responses for B stimulated cells using A controls, and uses B controls for
observed responses. Mean differences use A donor × cell-type strata. Both
methods share A-control standard deviations. Ten stratified splits produce
paired Wilcoxon tests and BH correction. Required layers, seeds and endpoints
are in [PBMC validation](experiments/PBMC_validation.md).

### Replogle perturbation recovery

`experiments/CANDID_runner.py` exposes `fit_background` and `score_replogle`
for the eight final targets. Use A-only input with `split='A'`, a
`perturbation` annotation containing `control` and one target, and expression
in the original fitted cell order. `REPLOGLE_RECIPES` chooses the encoder
profile and matching/readout for each target. Full recovery evaluation and
GSEA retain the upstream inputs documented in [provenance](experiments/figure_provenance.md).
This workflow is separate from the scGPT prediction experiment.

```python
from experiments.CANDID_runner import REPLOGLE_RECIPES, fit_background, score_replogle
# adata_a contains one target and its A controls in fitted cell order.
profile = REPLOGLE_RECIPES[target][0]
cf, model = fit_background(adata_a, profile=profile,
    obs_label="perturbation", ref_label="control", expr_label=target,
    output_path="outputs/replogle/target_cf.npy")
scores = score_replogle(adata_a, cf, target)
```

### CANDID–scGPT

[The scGPT workflow](experiments/scgpt/README.md) provides random pairing,
hard OT and soft sampling, fine-tuning, checkpoint selection, shared
prediction metrics and paired statistics. Every stage takes an explicit
workspace. Select the CPA interpreter for `fit-cf` and the CUDA interpreter
for scGPT stages:

```bash
python experiments/scgpt/run.py --workspace /path/to/scgpt_run --stage random
python experiments/scgpt/run.py --workspace /path/to/scgpt_run --stage fit-cf --python /path/to/candid/python
```

Follow the full stage order in that directory's README. Recompute statistics
from the included final per-perturbation scores in the separate evaluation
environment (SciPy 1.15.2):

```bash
python experiments/scgpt/analyze.py --scores-dir experiments/scgpt/reference --output-dir outputs/scgpt/analysis
```

## Reproducibility and versioning

CPU checks validate transport, expression transformations, row/gene alignment,
scoring and frozen statistical references. External-model training and scGPT
CUDA fine-tuning were not rerun for this release. Results may depend on
hardware, backend versions and archived checkpoint availability; see each
experiment's provenance notes.

Version metadata in `pyproject.toml`, `candid.__version__` and `CITATION.cff`
is synchronized. [CHANGELOG.md](CHANGELOG.md) records the manuscript revision.
Use the annotated `v1.1.0` Git tag for this software version and the MIT
[LICENSE](LICENSE) for this repository's code. External methods and pretrained
weights retain their upstream licenses. A Zenodo DOI is not assigned here.
