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
   cell and estimate the individual treatment-effect (ITE) matrix.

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
│   └── simulation/
│       ├── simulate.py
│       └── simulation_settings.csv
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

Large input data, model checkpoints, intermediate matrices and generated result
files are intentionally excluded from version control. See `data/README.md` for
the expected local data layout.

## Quick Start

```python
import anndata as ad
from candid import estimate_treatment_effects, learn_background_space

adata = ad.read_h5ad("data/adata14.h5ad")

cf, model = learn_background_space(
    adata=adata,
    obs_label="Groups",
    ref_label="1",
    expr_label="2",
    output_path="outputs/cf_matrices/CANDID_adata14_cf.npy",
    covariate_keys=[],
    latent_dim=40,
    max_epochs=200,
    batch_size=512,
)

cf, transport, ite_adata, ite_matrix = estimate_treatment_effects(
    adata=adata,
    cf_matrix=cf,
    obs_label="Groups",
    ref_label="1",
    expr_label="2",
    preweight_label="group",
    smoothness=1e-4,
    eps=1e-1,
    expression_transform="log1p_scale",
)

ite_adata.write_h5ad("outputs/ite_matrices/CANDID_adata14_ite.h5ad")
```

## Experiment Entrypoints

Simulation:

```bash
python experiments/CANDID_simulation.py \
  --adata data/adata14.h5ad \
  --out-dir outputs/simulation
```

Alzheimer disease:

```bash
python experiments/CANDID_AD.py \
  --adata data/alzheimer_data.h5ad \
  --out-dir outputs/ad
```

Kang IFN-beta PBMC:

```bash
python experiments/CANDID_PBMC.py \
  --adata data/kang_normalized_hvg.h5ad \
  --out-dir outputs/pbmc
```

Optional manuscript validation demos:

```bash
# Methods 2.3.4 / Fig. 6: donor-paired held-out IFN validation.
python experiments/CANDID_PBMC.py \
  --adata data/kang_normalized_hvg.h5ad \
  --out-dir outputs/pbmc_validation \
  --skip-main-run \
  --run-ifn-validation \
  --donor-label donor

# Supplementary Methods S5 / Supplementary Fig. S8: AD SPP1 pooled-library
# leave-one-out sensitivity analysis.
python experiments/CANDID_AD.py \
  --adata data/alzheimer_data.h5ad \
  --out-dir outputs/ad_spp1_sensitivity \
  --skip-main-run \
  --run-spp1-pool-loo \
  --pool-label donor_pool
```

The PBMC validation uses the predefined core IFN genes from the manuscript and
splits cells within donor x condition x cell-type strata. The AD sensitivity
analysis treats `AD1_AD2`, `AD3_AD4`, `AD5_AD6`, `Ct1_Ct2`, `Ct3_Ct4` and
`Ct5_Ct6` as pooled-library labels; it does not infer unresolved per-nucleus
donor identities.

Component ablations:

```bash
python experiments/CANDID_ablation.py \
  --adata data/adata14.h5ad \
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
