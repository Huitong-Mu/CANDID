# CANDID–scGPT for Figure 8

This directory contains the Random Pairing, Hard OT and Soft Sampling workflow
for the GEARS-processed Replogle K562 essential benchmark. The computation
workspace is supplied to every stage through --workspace. It contains the
processed data, upstream notebook, pretrained weights and generated outputs.

## Inputs

Arrange these inputs below the workspace directory.

- refs/PerturbSeqPredBenchmark at commit f8e00aa0b4f7d9e724bb6c12958b717f480cd935
- data/processed/replogle_k562_essential/perturb_processed.h5ad, the published
  simulation seed-1 split files and data_pyg/cell_graphs.pkl
- models/scGPT_human/args.json, vocab.json and best_model.pt from Whole-human

The scripts verify the tutorial notebook SHA-256
3ead8caf75950d43e757300644c4986590e884f7277fe1acdf575e93ac7ed7ef.
The formal Whole-human weight SHA-256 is
6cb5d451ab5c4b33eb673adbe4fddc61d2389df1b89b7651a9fe2e557572b922.
Data and upstream notebook sources are the
[benchmark repository](https://github.com/turbine-ai/PerturbSeqPredBenchmark/tree/f8e00aa0b4f7d9e724bb6c12958b717f480cd935).
The processed dataset is available from
[Harvard Dataverse](https://dataverse.harvard.edu/api/access/datafile/7458695).

The formal run used the benchmark's scGPT implementation, cell-gears 0.0.1,
flash-attn 1.0.4 and a single RTX 4090. Install the benchmark's dependencies
in a CUDA environment and expose one CUDA device. CF fitting uses the CANDID
CPA environment. Use --python to select the appropriate interpreter for
each stage.

## Stages

Invoke each stage in this order, with the same workspace path.

```bash
python experiments/scgpt/run.py --workspace /path/to/scgpt_run --stage random
python experiments/scgpt/run.py --workspace /path/to/scgpt_run --stage fit-cf --python /path/to/candid/python
python experiments/scgpt/run.py --workspace /path/to/scgpt_run --stage hard
python experiments/scgpt/run.py --workspace /path/to/scgpt_run --stage baseline-inference
python experiments/scgpt/run.py --workspace /path/to/scgpt_run --stage soft-ot
python experiments/scgpt/run.py --workspace /path/to/scgpt_run --stage audit-soft
python experiments/scgpt/run.py --workspace /path/to/scgpt_run --stage soft
python experiments/scgpt/run.py --workspace /path/to/scgpt_run --stage soft-inference
python experiments/scgpt/run.py --workspace /path/to/scgpt_run --stage score
python experiments/scgpt/run.py --workspace /path/to/scgpt_run --stage analyze
python experiments/scgpt/run.py --workspace /path/to/scgpt_run --stage plot
```

CF fitting uses 112,441 training cells, 20 dimensions, 200 epochs and batch
1024. Hard matching uses the historical affinity kernel, initial smoothness
0.05 and Sinkhorn epsilon 0.1. Soft transport recomputes balanced couplings
with a relative marginal tolerance of 1e-6, then samples a real control per
target per epoch. Couplings cover 101,750 targets in 737 perturbations.
Only the training graph's control-expression field changes.

Fine-tuning initializes the Whole-human encoder, value encoder and
transformer encoder. Random pairing runs 15 epochs with patience 10.
Hard and soft pairing run 10 epochs. All use seed 42, batch 64, sequence
length 1536, Adam at 1e-4, StepLR gamma 0.9, mixed precision and gradient
clipping at norm 1. Checkpoints are selected by strictly greater validation
Pearson. The formal run's best checkpoint was epoch 9 for each variant.

The random and soft trainers are adapted from the completed local training
scripts. The hard trainer applies the historical hard-pair adapter to the
same random trainer with the recorded ten-epoch schedule. These entrypoints
preserve the training equations and published notebook hash. Paths and
device checks were adapted for a user-supplied workspace.

## Evaluation and figure

The score stage uses the same test order for all three models. It reports
Pearson, Pearson DE, Pearson delta, Pearson delta DE, unbiased MMD squared
and PCA variance ratio. DE-specific scores exclude the 15 perturbations with
all-zero observed DE20 means, yielding 258 versus 273 perturbations.
MMD uses a training-derived PCA and the completed diagnostic run's fixed
random stream for bandwidth and per-perturbation row selection.
The analysis tests soft minus random differences with two-sided Wilcoxon
and Holm correction across the three Figure 8 endpoints.

To reproduce statistics from the included final per-perturbation scores:

```bash
python experiments/scgpt/analyze.py --scores-dir experiments/scgpt/reference --output-dir outputs/scgpt/analysis
```

To draw Figure 8 from those statistics, set CANDID_SCGPT_WORKSPACE to
outputs/scgpt and run experiments/scgpt/analysis/plot_figure.py.
The figure is written under analysis/Figure_8.

The reference directory holds the final Step 8 scores, Step 9 summaries
and final training metadata. Local verification reproduced all three
Figure 8 paired tests and macro summaries and rendered the final four-panel
layout. End-to-end GPU training and prediction were not rerun on this Mac.
The soft comparison reflects both revised OT convergence and epoch-wise
sampling with one training seed.
