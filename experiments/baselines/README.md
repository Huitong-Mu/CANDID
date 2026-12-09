# Simulation baselines

The Figure 4 and Supplementary Tables S2–S4 workflows use the following entrypoints.
Each script provides its input and training arguments with `--help`.

| Method | Entry point | Figure-specific source |
| --- | --- | --- |
| CINEMA-OT | `CINEMA_OT.py`, `run_cinemaot_counterfactual.py` | Original shared implementation and Dataset B adapter |
| CellOT | `CellOT.py`, `postprocess_cellot_counterfactual.py` | Train the external CellOT model, then convert its saved prediction to ITE |
| contrastiveVI | `contrastiveVI.py`, `run_contrastivevi_counterfactual.py` | Original representation and Dataset B decoded-expression adapter |
| CPA | `CPA.py`, `run_candid_cpa_counterfactual.py` | Dataset B adapter exports the CPA prediction alongside the raw CANDID fit |
| CellFlow | `CellFlow.py` | Official cellflow-tools 0.0.6 OTFM, 5000 iterations, batch 256, PCA 50, seed 42 |
| CRADLE-VAE | `CRADLE_VAE.py` | Official model, guide and counterfactual ELBO, 30 epochs, latent 40, seed 42 |
| Random Pairing | `pairing.py` | Same-state random control, without replacement when possible |
| Distribution Pairing | `pairing.py` | Per-cell expression minus the same-state control mean |
| Cell-type-stratified Mean Difference | `pairing.py` | Same-state treated mean minus control mean, assigned to each treated cell |

The external CRADLE-VAE checkout is supplied through `--repo-root`. The
manuscript used commit `e269dde72944d89e999da57d7a33666fd522bbfa`.
CellFlow requires its own JAX environment. Its forward effects are indexed by
control cells. Dataset B evaluation follows these cell IDs.

Example pairing run:

```bash
python experiments/baselines/pairing.py --adata outputs/dataset_b/adata0.h5ad --out-dir outputs/dataset_b_predictions
```

Repeat for seeds 0–9. `experiments/evaluate_dataset_b.py` scores the saved
effects and emits paired Wilcoxon tests and Holm adjustments within each metric.
The final CANDID figure scores use stability-calibrated effects from the
historical workflow documented in `experiments/figure_provenance.md`.
