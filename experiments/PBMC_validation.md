# Figure 6 strict A/B validation

```bash
python experiments/CANDID_PBMC.py --adata data/kang_normalized_hvg.h5ad --out-dir outputs/pbmc --skip-main-run --run-ifn-validation
```

The input requires log-normalized X, a raw counts layer, and condition,
donor and cell_type annotations. Ten fixed donor × condition × cell-type
stratified splits use seeds 42, 123, 2026, 7, 21, 84, 168, 314, 512 and 1024.
Each encoder uses A only, 20-dimensional negative-binomial reconstruction,
20 epochs, batch 1024 and the split seed. B stimulated cells are encoded and
matched to A controls using log-Sinkhorn regularization 0.05 and 500 iterations.

Mean differences use A donor × cell-type strata. The observed response uses
B stimulated expression minus the corresponding B control mean. Both
estimates and the observed response share A-control gene-wise sample SD,
floored at 0.1, and standardized values are clipped to [-10, 10].
Eligible strata have at least ten cells per condition in both subsets.
The code outputs S, P and canonical ISG scores, split metrics, paired
Wilcoxon tests and BH correction across ten endpoints.

The pooled analysis is invoked through the same entrypoint without
--skip-main-run. --heldout-b still supports a single prepartitioned A/B fit.

Saved Figure 6 effect files reproduce all ten splits' stratum scores.
The current local recomputation gives ISG15 correlation BH q=0.01171875,
while the stored figure table has 0.015155973880974605. The remaining nine
BH values agree. The archived table is provided in
reference/pbmc_paired_significance.csv. Numerical correlation differences,
ties and the SciPy Wilcoxon handling can affect this endpoint.
Full encoder retraining was not run on this machine because its CPA/JAX
runtime has the previously identified architecture incompatibility.
