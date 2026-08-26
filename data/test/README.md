# CANDID test dataset

The test dataset is one of the simulated datasets used in the CANDID study and
is provided as a minimal reproducible example for running the complete CANDID
workflow.

File:

`adata14.h5ad`

The dataset contains simulated single-cell gene-expression profiles from
control and perturbed cells.

This repository stores the file at `data/test/adata14.h5ad`. It can also be
downloaded directly from:

https://raw.githubusercontent.com/Huitong-Mu/CANDID/main/data/test/adata14.h5ad

Verified file metadata:

- Shape: 5,000 cells x 1,500 genes
- SHA-256: `1d027e893e06ec0297d9940137d87a77d275365d2b96b19395ccc97fea5d93f1`
- Required condition column: `adata.obs["Groups"]`
- Cell-state label used for simulation evaluation and optional OT
  preweighting: `adata.obs["group"]`
- Simulation ground-truth response-state label used only for evaluation:
  `adata.obs["Response_state"]`

Ground-truth simulation labels such as `Response_state` are not used to train
CANDID. They are included only to reproduce the simulation evaluation reported
in the manuscript.
