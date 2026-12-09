# CANDID training and figure provenance

The training profiles in [CANDID_runner.py](CANDID_runner.py) restore the model and
matching settings used for the figure inputs. The table describes the inputs to
the figures in the revised manuscript and supplement. Archived matrices are
needed to recover the original plotted results exactly.

| Figure | Plotted input and historical source | Core settings |
| --- | --- | --- |
| Figs. 2–3 (simulation), Fig. 4A/B, Figs. S1–S3 (Dataset A) | `Main_figures.ipynb` uses `cf_CANDID_sim.npy` and `ITE_CANDID_sim.h5ad`, byte-identical to the benchmark's original `adata14` artifacts. The Figure 4 plotting script reads `ITE_ARI_NMI_results.csv` (CANDID ARI 0.829877, NMI 0.814648). `指标计算.ipynb` calls `cpa_.py` through `beta_VAE_Cinema_OT.py`. | `simulation_a`: 40-dimensional CF space, 3-layer encoder, 2-layer decoder, 300-epoch cap, batch 256, LR 0.0005. Affinity smoothness starts at 0.001 and increases tenfold on numerical collapse. Sinkhorn–Knopp epsilon 0.01 and category marginal weighting. |
| Figs. 4C/D, S3 (Dataset B), S4 | `counterfactual_truth_metrics_summary.csv` and paired tests use the ten final ITE files from `run_candid_no_truth_counterfactual.py`, protocol `candid-observed-only-split-half-stability-v2`. CANDID mean RMSE 0.268195, cosine 0.752535. | `simulation_b`: 40-dimensional CF space, 2-layer encoder, 200 epochs, batch 512, LR 0.0001, CP10K-log input, affinity 0.0001 / epsilon 0.1 with the cross-state mask. These are the core effects before observed-only split-half calibration. |
| Figs. 2–3 (AD), Fig. 5, Figs. S1, S5–S7 (AD) | `alzheimer.ipynb` calls `alzheimer.py` and writes `cf_CANDID_az.npy` and `ITE_CANDID_az.h5ad`. Fig. S6 reuses the full ITE and plots six pool-omission reruns by `cpa_cf_ot_restored.py`. Fig. S7 uses the AD GSEA tables from the historical ITE. | `ad`: Scanpy scaling, 40-dimensional CF space, 2-layer encoder, 400 epochs, batch 512, LR 0.0001. Blockwise log-Sinkhorn by cell type, regularization 0.05, up to 1000 iterations, within-type 30-neighbor effect smoothing with strength 0.35. `ad_loo`: 300 epochs, log-Sinkhorn with a cross-type cost penalty, at most 200 iterations, using the unsmoothed effect. |
| Figs. 2–3 (PBMC), Figs. S1, S8–S10 (PBMC) | `Kang.ipynb` calls `cpa_cf_ot_restored.py` and writes `cf_CPA_kang_nb_v1.npy` and `ITE_CANDID_kang.h5ad`. The plot copies contain identical ITE and latent arrays. The supplement draws the frozen ISG, single-cell IFN and pathway score tables. | `pbmc_pooled`: 20-dimensional CF space, unscaled counts with negative-binomial loss, 500 epochs, batch 256, main/adversarial LR 0.0001/0.0002, KL warm-up 100, `reg_adv=30`. Uniform log-Sinkhorn with regularization 0.05, at most 500 iterations. Effects use log-normalized `adata.X`. |
| Figs. 6, S11 | `make_strict_fig6.py` reads `cell_scores_strict_ab.csv` from `run_strict_ab_validation.py`. Fig. 6 aggregates 50 donor × cell-type strata across ten predefined splits. | `pbmc_heldout`: 20-dimensional CF space, unscaled counts with negative-binomial loss, 20 epochs, batch 1024, KL warm-up 20, main/adversarial LR 0.0001/0.0002, `reg_adv=30`. Uniform log-Sinkhorn with regularization 0.05, at most 500 iterations. Fit on A and match B stimulated cells to A control cells. The seed is the split seed (42, 123, 2026, 7, 21, 84, 168, 314, 512, 1024). |
| Fig. 7 | `plot_e4_bioinformatics.py` reads the active-eight `mean_scores.csv` written by `score_active_e4.py`. It uses the frozen CANDID rankings from the original 12-perturbation A fit restricted to the eight retained perturbations. `run_candid_replogle.py` and `evaluate_formal12.py` provide the upstream CANDID fit and ranking code. | `replogle`: 20-dimensional CF space, 200 epochs, batch 1024, training scale cap 10, main/adversarial LR 0.0001/0.0002, KL warm-up 100, `reg_adv=30`, seed 42. Per-perturbation affinity smoothness 0.05, epsilon 0.1. The historical ranking uses prior scale 0.25. |
| Fig. 8 | The plot reads three Step 9 tables derived from `step8/results/evaluation/per_perturbation.csv`. The reference encoder and hard pairing were fit in Step 5. Step 7 contains diagnostics. Step 8 recomputes balanced couplings for soft sampling and trains the soft-pairing model. | `scgpt_encoder`: 20-dimensional CF space, 200 epochs, batch 1024, main/adversarial LR 0.0001/0.0002, KL warm-up 100, seed 42. The encoder uses the training perturbation labels. Hard pairing used regular Sinkhorn–Knopp with affinity 0.05 and epsilon 0.1. Soft pairing uses the balanced row probabilities in `soft_sampling_probabilities`. scGPT uses separate settings in `SCGPT_TRAINING`, including 15/10/10 epochs for random/hard/soft pairing. |
| Fig. 9 | `evaluate_selected_and_plot.py` reads the selected ASW/PCR and ARI/NMI tables for datasets 0, 5, 8, 12 and 14. The saved ITE metadata identify `cpa_.py` + `beta_VAE_Cinema_OT.py` with a 200-epoch cap for 0/8/12, the standard `CANDID.py` 200-epoch rerun for 5, and the original `adata14` artifacts for 14. | Use `simulation_a_200`, `legacy` and `simulation_a`, respectively, when rerunning the corresponding core workflows. |

The Dataset A notebook records a 300-epoch cap and early stopping. A later
`legacy80` archival script labels reused results as 80 epochs. The original
figure inputs do not carry epoch metadata, so the source of the exact fitted
checkpoint cannot be established from that label. The original affinity and
expression preprocessing were verified against the archived Dataset A CF and
ITE. The AD main-figure matching and effect smoothing were also verified against
the archived CF and ITE.

Table S1 reports a Gaussian pooled-PBMC setting and penalty-based AD OT. The
pooled PBMC and main AD figure artifacts instead lead to the source and settings
above. The general CPA training call uses the installed backend's split and
validation defaults. The archived simulation and AD training logs contain
validation metrics, despite Table S1 describing all-cell fitting. The matched full-cohort figures and the explicit PBMC/Replogle
hold-outs describe distinct analysis designs.

The profiles cover encoder training and OT. The figure-specific evaluation and
plotting pipelines still require their historical inputs and scripts, including
Dataset B stability calibration, the repeated PBMC splits and scoring, Replogle
ranking and GSEA, and the external scGPT checkpoint and training stack.
