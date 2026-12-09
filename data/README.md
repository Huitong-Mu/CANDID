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
