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
