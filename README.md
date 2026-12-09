# CANDID

CANDID is the code accompanying the manuscript:

**CANDID: Counterfactual Adversarial Non-linear Disentanglement for Individualized Perturbation-response Discovery**

Software version: `1.0.0`.

CANDID estimates cell-specific perturbation responses from unpaired single-cell
control and perturbed populations. The analysis workflow is:

1. learn a perturbation-depleted confounding-factor (CF) representation with a
   nonlinear variational representation model;
2. compute entropy-regularized optimal transport between perturbed and control
   cells in the CF space;
3. construct an OT-weighted counterfactual control profile for each perturbed
   cell and estimate the model-based cell-specific perturbation-effect matrix.

## Repository Layout

```text
CANDID/
├── candid/
│   ├── model.py          # CF learning and CANDID end-to-end routines
│   ├── ot.py             # OT-facing public API
│   ├── sinkhorn_knopp.py # local Sinkhorn-Knopp implementation
│   └── utils.py          # downstream analysis utilities
├── data/
│   ├── README.md
│   ├── download_test_data.py
│   ├── test/
│   │   ├── README.md
│   │   └── adata14.h5ad
│   └── simulation/
│       ├── simulate.py
│       └── simulation_settings.csv
├── examples/
│   └── run_test_dataset.py
├── experiments/
│   ├── CANDID_simulation.py
│   ├── CANDID_AD.py
│   ├── CANDID_PBMC.py
│   ├── CANDID_ablation.py
│   ├── evaluation.py
│   └── baselines/
```

## Installation

Create a clean Python environment from the pinned manuscript runtime
specification, then install the repository in editable mode.

```bash
conda env create -f environment.yml
conda activate candid
pip install -e .
```

Alternatively, install the pinned Python dependencies directly:

```bash
pip install -r requirements.txt
pip install -e .
```

The environment file is based on the `cpa_085_clean` analysis environment used
for manuscript runs and includes the pinned model, single-cell and benchmark
dependencies. Model-backend, scVI/scArches, scIB and optimal-transport
dependencies can be version-sensitive; use the pinned environment when
re-running manuscript workflows.

Key pinned package versions include:

| Component | Version |
| --- | --- |
| Python | 3.9.18 |
| PyTorch (`torch`) | 2.0.0 |
| scanpy | 1.9.8 |
| scIB | 1.1.7 |
| POT | 0.9.4 |
| cpa-tools | 0.8.5 |
| scvi-tools | 0.20.3 |
| anndata | 0.9.2 |
| numpy | 1.23.5 |
| pandas | 1.5.3 |
| scipy | 1.12.0 |
| scikit-learn | 1.3.2 |

## Reproducibility Notes

CANDID sets Python, NumPy and PyTorch random seeds in the analysis entrypoints
and requests deterministic cuDNN behavior when CUDA is available. Exact numeric
results can still vary slightly across CPU/GPU hardware, CUDA/cuDNN versions and
low-level linear-algebra backends. The pinned environment is provided to support
reproduction of the software implementation and manuscript analysis workflows;
it is not intended as a claim of pixel-identical regeneration of every
manuscript figure on all systems.

Large manuscript input data, model checkpoints, intermediate matrices and
generated result files are intentionally excluded from version control. The
simulation test dataset is included under `data/test/` for reproducible software
checking. See `data/README.md` for the expected local data layout.

## Test Dataset

A representative simulated dataset used in the CANDID study is provided for
testing the complete workflow.

Download:

[Download the CANDID test dataset](https://raw.githubusercontent.com/Huitong-Mu/CANDID/main/data/test/adata14.h5ad)

After downloading, place the file at:

```text
data/test/adata14.h5ad
```

The repository also includes `data/download_test_data.py`, which downloads the
same file and verifies its SHA-256 checksum:

```bash
python data/download_test_data.py
```

## Input Format

CANDID takes an AnnData object (`.h5ad`) with cells as observations and genes as
variables. Gene-expression values are stored in `adata.X`, and the experimental
condition must be provided in `adata.obs`.

For the provided simulation test dataset:

- `adata.X`: gene-expression matrix
- `adata.obs["Groups"]`: binary experimental condition; `1` is control and `2`
  is perturbed
- `adata.obs["group"]`: simulated cellular-state label used for simulation
  evaluation and optional OT preweighting
- `adata.obs["Response_state"]`: simulated ground-truth response-state label
  used only for evaluation

The verified test dataset has 5,000 cells and 1,500 genes. Ground-truth
simulation labels such as `Response_state` are not used to train CANDID. They
are included only to reproduce the simulation evaluation reported in the
manuscript.

## Quick Start

Clone the repository:

```bash
git clone https://github.com/Huitong-Mu/CANDID.git
cd CANDID
```

Create the analysis environment and install CANDID:

```bash
conda env create -f environment.yml
conda activate candid
pip install -e .
```

Download or verify the test dataset:

```bash
python data/download_test_data.py
```

Run CANDID on the test dataset:

```bash
python examples/run_test_dataset.py \
  --adata data/test/adata14.h5ad \
  --out-dir results/test_dataset \
  --epochs 200
```

For a short smoke check of the software path, use `--epochs 1`. The smoke
setting is intended only to verify execution and does not reproduce manuscript
analysis results.

## Verifying the Run

A successful run should create:

```text
results/test_dataset/
├── background_space.npy
├── counterfactual_expression.npy
├── transport_matrix.npy
├── cell_specific_effect.npy
└── cell_specific_effect.h5ad
```

The script prints the number of cells and genes and the shapes of the
background-space, counterfactual-expression, transport and perturbation-effect
matrices.

## Output

The test workflow produces three main outputs:

1. Counterfactual expression: `results/test_dataset/counterfactual_expression.npy`

   Estimated counterfactual control expression for the perturbed cells based on
   optimal-transport-weighted control references.

2. Transport matrix: `results/test_dataset/transport_matrix.npy`

   The entropy-regularized optimal-transport coupling between perturbed and
   control cells in the learned background-state representation.

3. Cell-specific perturbation effect:
   `results/test_dataset/cell_specific_effect.npy` and
   `results/test_dataset/cell_specific_effect.h5ad`

   The model-based cell-specific perturbation-effect matrix, calculated as the
   difference between the observed perturbed expression and its estimated
   counterfactual control expression.

For compatibility with earlier code, some files or variables may use the legacy
name `ITE`; these quantities correspond to model-based cell-specific
perturbation-effect estimates.

## Experiment Entrypoints

The CANDID training and matching profiles have separate settings. See
[Figure provenance and training profiles](experiments/figure_provenance.md)
for the input artifacts, historical workflows and remaining reproduction steps.

Simulation Dataset A:

```bash
python experiments/CANDID_simulation.py \
  --adata data/test/adata14.h5ad \
  --out-dir outputs/simulation
```

Dataset A writes `outputs/simulation/ITE_ARI_NMI_results.csv` after training,
using the fixed Figure 4A/B protocol. Use `--skip-evaluation` for inputs without
response-state labels.

See [Dataset B for Figure 4C/D](data/README.md#dataset-b-for-figure-4cd) to
generate the ten paired simulations and score saved predictions. Use
`--profile simulation_b` for the Dataset B core effects before split-half
calibration. Use `--profile legacy` to run the earlier GitHub demonstration
settings.

Alzheimer disease (use the processed expression matrix):

```bash
python experiments/CANDID_AD.py \
  --adata data/alzheimer_cinemaot_exact.h5ad \
  --out-dir outputs/ad
```

Add `--run-spp1-pool-loo` for the pooled-library sensitivity analysis
(Supplementary Fig. S6). An existing Figure 5 effect file can be passed with
`--full-ite` when running the leave-one-out analysis.

Kang IFN-beta PBMC (pooled, with a `counts` layer):

```bash
python experiments/CANDID_PBMC.py \
  --adata data/kang_normalized_hvg.h5ad \
  --out-dir outputs/pbmc
```

For each predefined Figure 6 split, supply the disjoint A and B AnnData files
and the split seed to run encoder training and B-to-A OT:

```bash
python experiments/CANDID_PBMC.py \
  --adata data/kang_A.h5ad --heldout-b data/kang_B.h5ad \
  --seed 42 --out-dir outputs/pbmc_seed42
```


Component ablations:

```bash
python experiments/CANDID_ablation.py \
  --adata data/test/adata14.h5ad \
  --full_cf outputs/simulation/cf_matrices/CANDID_adata14_cf.npy \
  --out_dir outputs/ablation \
  --methods wo_adv linear nn
```

Default labels follow the local manuscript scripts:

- simulation: `Groups` with control `1`, perturbed `2`, preweighting by `group`;
- Alzheimer disease: `condition` with `Control` and `Disease`, preweighting by
  `cell_type`;
- PBMC: `condition` with `ctrl` and `stimulated`, preweighting by `cell_type`.

Use CLI arguments to override these names when your AnnData uses different
metadata columns.

## Evaluation

`experiments/evaluation.py` contains the project evaluation utilities used for
CF and ITE benchmarking, including ASW/PCR-style CF metrics and ARI/NMI
response-state recovery metrics.

Score a saved effect file without retraining:

```bash
python experiments/evaluation.py \
  --adata data/test/adata14.h5ad \
  --ite outputs/simulation/ite_matrices/CANDID_adata14_ite.h5ad
```

To generate the plotting table with multiple methods, repeat
`--model-ite MODEL FILE` in place of `--ite` and write the table with
`--out outputs/ITE_ARI_NMI_results.csv`. Use the model names from the figure.
The evaluator aligns raw ITE rows to the source treated-cell IDs, standardizes
the features, applies PCA (up to 15 components), and standardizes the PCs
again. It runs K-means with four clusters, 50 initializations and seed 42. The
response-state labels enter only the ARI and minimum-normalized NMI scoring.

The Dataset A evaluator follows the archived `evaluate_and_plot_legacy_ari_nmi.py`
used for Figure 4A/B. That protocol keeps the same PCA rule for every method.
The cell-type-stratified mean-difference input has five distinct effect
vectors and only four substantive PCs. With the second standardization,
round-off in the other PCs can change its K-means result. The archived
plotting table reports ARI 0.001617 and NMI 0.003253 for that baseline.

Saved ITE files must use an H5AD format readable by the evaluation environment.
For example, an archive with a nullable-string cell index requires a newer
AnnData reader or a copy written with a plain string index.

The manuscript compares CANDID with CINEMA-OT, CellOT, contrastiveVI and CPA.
The corresponding baseline scripts under `experiments/baselines/` may require
their model-specific dependencies.

`experiments/CANDID_ablation.py` provides compact component ablations for the
representation model and OT matching. Complete model runs use the standard
dataset-specific scripts above.

Manuscript figure notebooks are not included in this repository because they
depend on local result aggregation and plotting assets. The reproducible code
entrypoints above generate the CF, ITE and evaluation outputs used for analysis.

## Release and Archival

For citation, use the fixed software release and repository metadata in
`CITATION.cff`. The manuscript release should be archived as GitHub release
`v1.0.0` and deposited in Zenodo to obtain a permanent DOI.

## Data Summary

The manuscript analyses:

- 15 simulated perturbation datasets generated with scsim/CINEMA-OT-style
  settings; each contains 5,000 cells and 1,500 genes;
- the Alzheimer disease entorhinal-cortex snRNA-seq dataset from Grubman et al.,
  GEO `GSE138852`;
- the Kang et al. IFN-beta PBMC dataset, GEO `GSE96583`, using a processed
  AnnData object with 13,576 cells and 5,000 HVGs.

See `data/README.md` for expected local file organization.

Simulation baseline entrypoints and their training settings are listed in
[baselines](experiments/baselines/README.md). Dataset B evaluation also writes
paired Wilcoxon signed-rank results and Holm corrections within each metric.
[Reference statistics](experiments/reference/wilcoxon_dataset_b.csv) reproduce
the eighteen comparisons in Supplementary Table S4.

The five component variants and their Dataset A/B evaluation commands are
documented in [ablations](experiments/ablation/README.md).
The historical Table S5 and Dataset B summary are under
[reference results](experiments/reference/).

AD GSEA commands and frozen gene sets are documented in
[AD GSEA](experiments/ad_gsea/README.md). Figure 6 and Supplementary Figure S11
use the [strict A/B PBMC workflow](experiments/PBMC_validation.md), including
mean differences, common A-control scales, paired Wilcoxon tests and BH correction.

The [CANDID–scGPT workflow](experiments/scgpt/README.md) provides the three
pairing strategies, fine-tuning, shared evaluation and Figure 8 statistics.
The [Dataset A stability workflow](experiments/simulation_a/README.md) is
integrated into CANDID_simulation.py with --stability and produces Figure 9.
