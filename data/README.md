# Data

This repository does not track large `.h5ad`, `.npy`, `.pt`, or compressed
count files, except for the representative simulation test dataset at
`data/test/adata14.h5ad`. The experiments expect AnnData objects with cells in
`obs` and genes in `var`.

## Test dataset

The official CANDID test dataset is:

```text
data/test/adata14.h5ad
```

It is one of the simulated perturbation datasets used in the CANDID study and
can be downloaded directly from:

https://raw.githubusercontent.com/Huitong-Mu/CANDID/main/data/test/adata14.h5ad

To download or verify the file:

```bash
python data/download_test_data.py
```

The file has SHA-256 checksum:

```text
1d027e893e06ec0297d9940137d87a77d275365d2b96b19395ccc97fea5d93f1
```

The test dataset contains 5,000 cells and 1,500 genes. Its required simulation
metadata columns are:

- `Groups`: binary experimental condition, with `1` as control and `2` as
  perturbed
- `group`: simulated cellular-state label used for simulation evaluation and
  optional OT preweighting
- `Response_state`: simulated ground-truth response-state label used only for
  evaluation

`Response_state` is not used to train CANDID.

Datasets described in the manuscript:

- Simulated perturbation datasets: 15 AnnData files generated with the
  CINEMA-OT/scsim simulation strategy. Each dataset contains 5,000 cells and
  1,500 genes: 1,000 baseline-expression genes plus 500 response-associated
  genes. The project files use `Groups` for control/perturbed status, `group`
  for latent cell state, and `Response_state` for ground-truth response state.
- Alzheimer disease entorhinal-cortex dataset: Grubman et al. snRNA-seq,
  GEO accession `GSE138852`. Controls are neurologically healthy individuals;
  disease cells are Alzheimer disease nuclei. Cell-type annotations are used
  as intrinsic cellular-state labels.
- IFN-beta PBMC dataset: Kang et al. PBMC perturbation dataset,
  GEO accession `GSE96583`, using the processed AnnData version with 13,576
  cells and 5,000 highly variable genes. Unstimulated cells are controls and
  IFN-beta-stimulated cells are treated cells.

Place local data files here or pass paths explicitly to the scripts under
`experiments/`.

Simulation-related files are kept in `data/simulation/`:

- `simulate.py`: scsim-style simulator used to generate baseline expression
  matrices for the simulated perturbation datasets.
- `simulation_settings.csv`: manuscript-level settings and local label names
  used by the simulation experiments.

## Dataset B for Figure 4C/D

Generate the ten datasets with the fixed design in
[`dataset_b_config.json`](simulation/dataset_b_config.json).

```bash
python data/simulation/generate_dataset_b.py --output-dir outputs/dataset_b
```

The generator reuses the shared scsim engine and writes `adata0.h5ad` through
`adata9.h5ad` plus a manifest. Each dataset contains 5,000 cells, 1,000
background genes and 500 response genes. Observed counts are in `X`.
`X0_true` and `X1_true` are paired expected-count layers. `ITE_true` is their
raw-scale difference. The paired layers and response annotations are
available as evaluation truth. The CANDID Dataset B training profile uses the
observed counts and observed condition and cell-state metadata.

Score saved method outputs using H5AD files in
`<predictions-dir>/<method>/adata<seed>_ite.h5ad`. Each file stores effects in
`X` on the CP10K-log1p scale with the original cell and gene IDs.

```bash
python experiments/evaluate_dataset_b.py \
  --data-dir outputs/dataset_b \
  --predictions-dir outputs/dataset_b_predictions \
  --output-dir outputs/dataset_b_metrics
```

The evaluator aligns the paired means to each method's cell and gene IDs,
normalizes each potential outcome separately to 10,000 counts per cell, then
subtracts the log1p-transformed control from the treated potential outcome.
It reports element-wise RMSE and the mean per-cell cosine over rows with
nonzero norms. It writes scores by seed and summarizes the mean, sample SD and
SEM across seeds. Use `--methods` or `--seeds` to run a subset.

The [per-seed scores](simulation/dataset_b_reference/counterfactual_truth_metrics_by_seed.csv)
and [summary](simulation/dataset_b_reference/counterfactual_truth_metrics_summary.csv)
were recomputed from the final prediction files used for Figure 4C/D. The
CANDID rows use its final stability-calibrated effects. See the
[figure provenance](../experiments/figure_provenance.md) for the upstream
training and calibration workflow. Some methods submit effects for different
source cells. For example, the original forward CellFlow predictions are
indexed by control cells. The evaluator uses the supplied cell IDs.

## Access and local organization

| Analysis | Source | Required local input |
| --- | --- | --- |
| Dataset A | Included `data/test/adata14.h5ad`; original simulation engine and settings in `data/simulation/` | The stability experiment additionally needs the original adata0, adata5, adata8 and adata12 files |
| Dataset B | Generated locally with `generate_dataset_b.py` | Ten `adata<seed>.h5ad` files, seeds 0–9, with paired truth layers |
| AD | [GEO GSE138852](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE138852) | The manuscript-processed `alzheimer_cinemaot_exact.h5ad`, with `condition`, `cell_type` and `donor_pool` |
| IFN-β PBMC | [GEO GSE96583](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE96583) | `kang_normalized_hvg.h5ad`, with log-normalized X, raw `counts`, `condition`, `donor` and `cell_type` |
| Replogle | [Frozen PerturbSeqPredBenchmark](https://github.com/turbine-ai/PerturbSeqPredBenchmark/tree/f8e00aa0b4f7d9e724bb6c12958b717f480cd935) and [processed K562 essential data](https://dataverse.harvard.edu/api/access/datafile/7458695) | The gene-recovery analysis uses annotated A/B subsets; scGPT uses the GEARS-processed input and fixed split files |
| scGPT weights | [Official pretrained model zoo](https://github.com/bowang-lab/scGPT#pretrained-scgpt-model-zoo) | Whole-human `args.json`, `vocab.json` and `best_model.pt` |

GEO provides the source studies. Those downloads are not the exact
manuscript-processed H5AD files. Preserve the final preprocessing, annotations,
cell IDs, gene order and expression layers when reusing archived analyses.
The supplied source files do not provide a public download for every
processed AD/PBMC object or all original Dataset A realizations; these must be
provided separately. The example dataset and Dataset B generator are available
within this repository. Do not substitute Dataset B for Dataset A.

Suggested layout:

```text
data/
  test/adata14.h5ad
  alzheimer_cinemaot_exact.h5ad
  kang_normalized_hvg.h5ad
outputs/
  dataset_b/adata0.h5ad ... adata9.h5ad
  dataset_b_predictions/<method>/adata<seed>_ite.h5ad
  simulation_a/
  ad/
  pbmc_validation/
/path/to/scgpt_run/
  refs/PerturbSeqPredBenchmark/
  data/processed/replogle_k562_essential/
  models/scGPT_human/
```

The scGPT workflow verifies its reference notebook SHA-256. The final
Whole-human weight has SHA-256
`6cb5d451ab5c4b33eb673adbe4fddc61d2389df1b89b7651a9fe2e557572b922`.
See [scGPT inputs and stages](../experiments/scgpt/README.md) for the complete
workspace layout, upstream revision and split requirements.
Historical AD gene sets are included under
`experiments/ad_gsea/gene_sets/`; their size filters, permutation seed and
ranking protocol are documented in that experiment.
