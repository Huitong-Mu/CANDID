# AD GSEA and microglial signaling

Use the saved Figure 5 ITE with cell_type and donor_pool annotations.

```bash
python experiments/ad_gsea/run_ad_candid_gsea.py --ite outputs/ad/ite_matrices/CANDID_AD_ite.h5ad --output-dir outputs/ad_gsea --gene-set-dir experiments/ad_gsea/gene_sets
python experiments/ad_gsea/microglial_signaling.py --results outputs/ad_gsea --output-dir outputs/ad_gsea/figures
```

Rankings use median effects within eligible pooled-library × cell-type strata,
then the median across pools. The thresholds are 20 cells and two pools.
The included Hallmark 2020, Reactome 2022 and GO BP 2023 GMT files are the
historical gene sets. GSEApy 0.10.8 runs 1000 permutations with seed 42,
gene set sizes 10–500, and reports NES, FDR and leading-edge genes.
Significant results use FDR < 0.05.

The microglial script reproduces Supplementary Figure S7 using the
phospholipase C-activating GPCR pathway and the leading-edge genes
CX3CR1, P2RY12 and LPAR6 across the three AD pools. This provides the
SPP1-independent signaling analysis. The original script's output filenames
retain the older S9 numbering. The current manuscript calls this figure S7.

AD fitting and matching use the existing CANDID_AD.py entrypoint.
The main profile uses blockwise cell-type OT, original expression-scale
subtraction and within-type effect smoothing. Pool omission uses the
ad_loo profile. A saved full-data ITE can be supplied with --full-ite.
The original CF evaluation and baseline entrypoints remain available.
