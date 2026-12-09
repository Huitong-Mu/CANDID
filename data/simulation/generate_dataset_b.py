#!/usr/bin/env python3
"""Generate the paired scsim simulations used for Figure 4C/D."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import anndata as ad
import numpy as np
import pandas as pd

if __package__:
    from .simulate import ScSim
else:
    from simulate import ScSim


DEFAULT_CONFIG = Path(__file__).with_name("dataset_b_config.json")
DEFAULT_OUTPUT_DIR = Path("outputs/dataset_b")


def _stratified_treatment_assignment(
    cell_state: np.ndarray,
    response_state: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return a near-50/50 treatment assignment within every truth stratum."""
    treated = np.zeros(cell_state.shape[0], dtype=bool)
    for cell_label in np.unique(cell_state):
        for response_label in np.unique(response_state):
            idx = np.flatnonzero(
                (cell_state == cell_label) & (response_state == response_label)
            )
            rng.shuffle(idx)
            treated[idx[: len(idx) // 2]] = True
    return treated


def _common_noise_control_mean(response_sim: ScSim) -> np.ndarray:
    """Construct X(0) using the same cell/gene noise realization as X(1).

    scsim first constructs cell-gene means and then applies a Gamma biological
    dispersion factor.  We recover that realized factor from the treated
    potential outcome and apply it to the no-treatment base mean.  Therefore
    X(0) and X(1) share library size and biological noise; their difference is
    induced only by the response-state-specific DE program.
    """
    treated_mean = response_sim.cellgenemean.to_numpy(dtype=np.float64)
    treated_updated = response_sim.updatedmean.to_numpy(dtype=np.float64)

    base_gene_mean = response_sim.geneparams["gene_mean"].to_numpy(
        dtype=np.float64
    )
    base_gene_fraction = base_gene_mean / base_gene_mean.sum()
    library_size = response_sim.cellparams["libsize"].to_numpy(dtype=np.float64)
    control_mean = library_size[:, None] * base_gene_fraction[None, :]

    noise_multiplier = np.divide(
        treated_updated,
        treated_mean,
        out=np.ones_like(treated_updated),
        where=treated_mean > 0,
    )
    return control_mean * noise_multiplier


def generate_dataset(seed: int, config: dict) -> ad.AnnData:
    """Generate one replicate with factual counts and paired latent means."""
    n_cells = config["n_cells"]
    n_background_genes = config["background"]["ngenes"]
    n_response_genes = config["response"]["ngenes"]
    n_cell_states = config["background"]["ngroups"]
    n_response_states = config["response"]["ngroups"]

    streams = np.random.SeedSequence(seed).spawn(4)
    background_ss, response_ss, assignment_ss, count_ss = streams
    background_seed = int(background_ss.generate_state(1, dtype=np.uint32)[0])
    response_seed = int(response_ss.generate_state(1, dtype=np.uint32)[0])
    assignment_rng = np.random.default_rng(assignment_ss)
    count_rng = np.random.default_rng(count_ss)

    background_sim = ScSim(
        ncells=n_cells, seed=background_seed,
        groupprob=np.repeat(1.0 / n_cell_states, n_cell_states),
        **{**config["common_scsim"], **config["background"]},
    )
    background_sim.simulate()

    response_sim = ScSim(
        ncells=n_cells, seed=response_seed,
        groupprob=np.repeat(1.0 / n_response_states, n_response_states),
        **{**config["common_scsim"], **config["response"]},
    )
    response_sim.simulate()

    cell_state = background_sim.cellparams["group"].to_numpy(dtype=np.int16)
    response_state = response_sim.cellparams["group"].to_numpy(dtype=np.int16)
    treated = _stratified_treatment_assignment(
        cell_state, response_state, assignment_rng
    )

    background_true = background_sim.updatedmean.to_numpy(dtype=np.float32)
    response_x0 = _common_noise_control_mean(response_sim).astype(np.float32)
    response_x1 = response_sim.updatedmean.to_numpy(dtype=np.float32)

    x0_true = np.concatenate([background_true, response_x0], axis=1)
    x1_true = np.concatenate([background_true, response_x1], axis=1)
    ite_true = x1_true - x0_true

    # Factual counts use the potential-outcome mean selected by randomized
    # treatment.  Background counts retain the original scsim count draw.
    observed_response_mean = np.where(treated[:, None], response_x1, response_x0)
    observed_response = count_rng.poisson(observed_response_mean).astype(np.int32)
    observed_background = background_sim.counts.to_numpy(dtype=np.int32)
    observed = np.concatenate([observed_background, observed_response], axis=1)

    obs = background_sim.cellparams.copy()
    obs["group"] = cell_state.astype(np.int64)
    obs["Groups"] = np.where(treated, 2, 1).astype(np.int64)
    obs["condition"] = pd.Categorical(
        np.where(treated, "treated", "control"),
        categories=["control", "treated"],
    )
    # Response_state is a potential response label for every cell, rather than
    # an observed-state label that collapses all controls to one class.
    obs["Response_state"] = response_state.astype(np.int64)
    obs["Potential_Response"] = response_state.astype(np.int64)
    obs["Observed_state"] = np.where(treated, response_state, 0).astype(np.int64)
    obs["dataset_seed"] = int(seed)

    background_names = list(background_sim.genenames)
    response_names = [f"gene_{i}" for i in range(n_response_genes)]
    var_names = background_names + response_names

    response_de_ratio = np.vstack(
        [
            response_sim.geneparams[f"group{k}_DEratio"].to_numpy(
                dtype=np.float32
            )
            for k in range(1, n_response_states + 1)
        ]
    )
    response_is_explicit_de = np.any(
        ~np.isclose(response_de_ratio, 1.0, rtol=1e-6, atol=1e-7), axis=0
    )

    var = pd.DataFrame(index=pd.Index(var_names, name="gene"))
    var["gene_component"] = pd.Categorical(
        ["background"] * n_background_genes + ["response"] * n_response_genes,
        categories=["background", "response"],
    )
    var["is_response_gene"] = np.r_[
        np.zeros(n_background_genes, dtype=bool),
        np.ones(n_response_genes, dtype=bool),
    ]
    var["response_DE_in_any_state"] = np.r_[
        np.zeros(n_background_genes, dtype=bool), response_is_explicit_de
    ]

    adata = ad.AnnData(X=observed, obs=obs, var=var)
    adata.layers["X0_true"] = x0_true
    adata.layers["X1_true"] = x1_true
    adata.layers["ITE_true"] = ite_true

    adata.uns["attribution"] = np.full(
        (n_cell_states, n_response_states),
        1.0 / n_response_states,
        dtype=np.float32,
    )
    adata.uns["response_de_ratio"] = response_de_ratio
    adata.uns["counterfactual_truth"] = {
        "definition": "ITE_true = X1_true - X0_true",
        "scale": "latent expected raw counts after shared scsim biological noise",
        "background_effect": "exactly zero for all background genes on the raw scale",
        "pairing": "X0_true and X1_true share cell identity, library size, and noise",
    }
    adata.uns["simulation_config"] = {
        "dataset_seed": int(seed),
        "background_seed": int(background_seed),
        "response_seed": int(response_seed),
        "n_cells": int(n_cells),
        "n_genes": int(n_background_genes + n_response_genes),
        "n_background_genes": int(n_background_genes),
        "n_response_genes": int(n_response_genes),
        "n_cell_states": int(n_cell_states),
        "n_response_states": int(n_response_states),
        "treatment_fraction": float(treated.mean()),
        "generator": "scsim with paired potential-outcome construction",
    }
    return adata


def _validate_dataset(adata: ad.AnnData, config: dict) -> dict:
    x0 = adata.layers["X0_true"]
    x1 = adata.layers["X1_true"]
    ite = adata.layers["ITE_true"]
    n_background = config["background"]["ngenes"]
    if not np.isfinite(x0).all() or not np.isfinite(x1).all():
        raise ValueError("Potential outcomes must be finite.")
    if not np.array_equal(ite, x1 - x0) or np.any(ite[:, :n_background] != 0):
        raise ValueError("Potential outcomes violate the paired ITE definition.")
    obs = adata.obs
    strata = obs.assign(treated=obs["Groups"].eq(2)).groupby(
        ["group", "Response_state"], observed=True
    )["treated"].agg(["sum", "size"])
    if not np.array_equal(strata["sum"], strata["size"] // 2):
        raise ValueError("Treatment assignment differs from the stratified half split.")
    response_ite = ite[:, n_background:]
    return {
        "n_cells": adata.n_obs,
        "n_genes": adata.n_vars,
        "n_cell_states": int(obs["group"].nunique()),
        "n_response_states": int(obs["Response_state"].nunique()),
        "n_control": int(obs["Groups"].eq(1).sum()),
        "n_treated": int(obs["Groups"].eq(2).sum()),
        "response_ite_nonzero_fraction": float(np.mean(response_ite != 0)),
        "response_ite_rmagnitude": float(np.sqrt(np.mean(response_ite ** 2))),
    }


def generate_all(config: dict, output_dir: Path, *, overwrite: bool = False) -> None:
    seeds = config["seeds"]
    if not seeds or any(type(seed) is not int or seed < 0 for seed in seeds):
        raise ValueError("Configure at least one nonnegative integer seed.")
    if len(seeds) != len(set(seeds)):
        raise ValueError("Dataset B seeds must be unique.")
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [output_dir / f"adata{seed}.h5ad" for seed in seeds]
    protected = [*paths, output_dir / "manifest.csv", output_dir / "manifest.json"]
    if not overwrite:
        for path in protected:
            if path.exists():
                raise FileExistsError(f"{path} exists. Choose an empty output directory or use --overwrite.")
    rows = []
    for seed, path in zip(seeds, paths):
        data = generate_dataset(seed, config)
        summary = _validate_dataset(data, config)
        with NamedTemporaryFile(dir=output_dir, suffix=".h5ad", delete=False) as handle:
            temporary = Path(handle.name)
        try:
            data.write_h5ad(temporary, compression="gzip")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        rows.append({"seed": seed, "file": path.name, **summary})
        print(f"Generated seed {seed} at {path}", flush=True)
        del data
    pd.DataFrame(rows).to_csv(output_dir / "manifest.csv", index=False)
    (output_dir / "manifest.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--overwrite", action="store_true", help="Replace files in the output directory.")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    generate_all(config, args.output_dir, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
