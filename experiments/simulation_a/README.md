# Dataset A and Figure 9 stability

The Dataset A experiment includes the original primary adata14 analysis
and the stability subset adata0, adata5, adata8, adata12 and adata14.
The shared public entrypoint is experiments/CANDID_simulation.py.

Run the five CANDID profiles from the original Dataset A files:

```bash
python experiments/CANDID_simulation.py --stability --train-selected --data-dir /path/to/ScsimBenchmarkData --out-dir outputs/simulation_a/stability_models
```

This writes CANDID CF and ITE files in the usual cf_matrices and ite_matrices
subdirectories. The comparative evaluation also requires the original
baseline matrices listed in stability.py.

Redraw the paper's Figure 9 from the included plotting tables:

```bash
python experiments/CANDID_simulation.py --stability --plot-only --reference-dir experiments/simulation_a/reference --out-dir outputs/simulation_a/stability
```

To recompute metrics from saved matrices and draw a new Figure 9:

```bash
python experiments/CANDID_simulation.py --stability --data-dir /path/to/ScsimBenchmarkData --cf-dir /path/to/cf_matrices --ite-dir /path/to/ite_matrices --out-dir outputs/simulation_a/stability_recomputed
```

The evaluation uses the original selected-dataset filenames and methods.
CF metrics use the historical Scanpy/scIB evaluation routine. CANDID effects
use saved X_ite_ari or X_ari representations where available. Other effect
representations are standardized, reduced by PCA and standardized again.
The Figure 9 historical ARI/NMI routine searches k=2 through 8 and retains
the highest ARI, with n_init=30 and arithmetic NMI. Figure 4's fixed-k
evaluation is documented separately in the main README.

The archived Figure 9 table has undefined ARI/NMI for adata0, whose
Response_state has one class. Plotting omits those undefined values.
A local replay matches the CANDID, CPA and contrastiveVI effect rows.
Four CINEMA-OT rows differ when replayed from the currently saved ITEs.
The reference tables are the exact inputs used by the paper figure.
Recomputation writes its results to the requested output directory.

The matching training profiles are recorded in CANDID_runner.py and
figure_provenance.md. Datasets 0, 8 and 12 used the legacy simulation
trainer capped at 200 epochs, dataset 5 used the standard 200-epoch
profile, and dataset 14 reuses the original saved result.
Output filenames use Figure_9.
