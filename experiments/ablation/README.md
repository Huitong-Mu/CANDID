# Component ablations

Run the five variants for one Dataset A or B input:

```bash
python experiments/CANDID_ablation.py --adata outputs/dataset_b/adata0.h5ad --full-cf outputs/dataset_b_predictions/CANDID/adata0_background.npy --full-ite outputs/dataset_b_predictions/CANDID/adata0_ite.h5ad --out-dir outputs/ablation/adata0
```

The driver reuses the supplied final Full ITE and full-cohort CF, trains
the historical nonlinear reconstruction model without adversarial loss and
the linear VAE with a condition discriminator, and produces same-state
nearest-neighbor and unweighted control-mean matching variants. Training
defaults are 200 epochs, latent dimension 40, batch 512 and seed 42.
The nonlinear ablation uses beta 0. The linear variant uses beta 0.02 and
adversarial weight 0.01. Its condition residual strength is 0 for the ITE
results in Figure S3.

The component implementations are the historical `candid_wo_adv.py`,
`linear_candid.py` and `candid_nn.py` used for those figure inputs.
Both fitting ablations normalize factual counts to CP10K-log1p. NoMatch and
NN reuse the Full representation and compare only within cell state.
NoMatch subtracts the same-state control mean. NN subtracts the closest
same-state control.

For Dataset A, score a run using:

```bash
python experiments/evaluate_ablation.py --dataset a --data data/test/adata14.h5ad --predictions outputs/ablation/adata14 --out-dir outputs/ablation_scores_a
```

For Dataset B, run all ten datasets into `outputs/ablation/adata0` through
`adata9`, then use:

```bash
python experiments/evaluate_ablation.py --dataset b --data outputs/dataset_b --predictions outputs/ablation --out-dir outputs/ablation_scores_b
```

The archived Table S5 contains mixed sources. Full ASW/PCR are copied from
the formal Dataset A comparison. NoMatch and NN inherit Full CF scores.
Linear ASW/PCR use a separate seed-42 retraining with residual strength 0.5,
while its ARI/NMI and Dataset B effect metrics use the prior residual-0
outputs. The reference table and Dataset B summary are under
`experiments/reference/`. These source differences must be retained when
reconstructing Table S5.

The current machine verified saved-output calculations and matching.
Full external-model retraining depends on the corresponding model environments.
