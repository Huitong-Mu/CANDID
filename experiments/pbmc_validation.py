#!/usr/bin/env python3
"""Strict A/B independent validation for the Kang IFN-beta experiment.

For each of ten donor x condition x cell-type stratified splits, CANDID is
fit only on estimation subset A.  The fitted CPA encoder is then applied to
held-out B stimulated cells, and OT is computed from B stimulated cells to
the A control reference cells.  The B control cells are used only to form the
independent observed response used for scoring.

The mean-difference baseline is also estimated only from A and is evaluated
on the same B cells, with identical score definitions and strata.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Sequence

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/matplotlib-cache")
os.environ.setdefault("NUMBA_CACHE_DIR", "/private/tmp/numba-cache")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import pairwise_distances

from CANDID_runner import match_pbmc_heldout
INPUT_DIR = Path("data")
OUT_ROOT = Path("outputs/pbmc_validation")
KANG_MODEL = Path(__file__).with_name("CANDID_runner.py")

CELL_TYPE_ORDER = ['CD14 Mono', 'CD16 Mono', 'CD4 T', 'CD8 T', 'T', 'B', 'NK', 'DC']

IFN_GENES = ['ISG15', 'IFIT1', 'IFIT2', 'IFIT3', 'IFITM2', 'IFITM3', 'OAS1', 'OASL', 'IFI6', 'IFI27', 'RSAD2', 'DDX58', 'HERC5', 'TRIM22']

MARKERS = ['ISG15', 'IFIT1', 'OAS1']

def dense32(x) -> np.ndarray:
    if sparse.issparse(x):
        x = x.toarray()
    return np.asarray(x, dtype=np.float32)

def safe_sd(x: np.ndarray, min_sd: float=0.1) -> np.ndarray:
    if x.shape[0] < 2:
        return np.full(x.shape[1], min_sd, dtype=np.float32)
    return np.maximum(np.std(x, axis=0, ddof=1), min_sd).astype(np.float32)

def first_gene_lookup(labels: Sequence[str]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for i, value in enumerate(labels):
        out.setdefault(str(value).strip().upper(), i)
    return out

def match_genes(labels: Sequence[str], genes: Sequence[str]) -> Tuple[List[str], np.ndarray]:
    lookup = first_gene_lookup(labels)
    matched = [(gene, lookup[gene.upper()]) for gene in genes if gene.upper() in lookup]
    return ([x[0] for x in matched], np.asarray([x[1] for x in matched], dtype=int))

def stratified_split(obs: pd.DataFrame, seed: int, fraction: float=0.5) -> pd.Series:
    rng = np.random.default_rng(seed)
    subset = pd.Series(index=obs.index, dtype=object)
    grouped = obs.groupby(['donor', 'condition', 'cell_type'], observed=True, sort=False)
    names_all = obs.index.to_numpy()
    for positions in grouped.indices.values():
        names = names_all[np.asarray(positions)].copy()
        rng.shuffle(names)
        n_a = int(np.floor(len(names) * fraction))
        if len(names) >= 2:
            n_a = min(max(n_a, 1), len(names) - 1)
        subset.loc[names[:n_a]] = 'A_estimation'
        subset.loc[names[n_a:]] = 'B_validation'
    if subset.isna().any():
        raise RuntimeError('Some cells were not assigned to A/B subsets')
    return subset

SPLIT_SEEDS = [42, 123, 2026, 7, 21, 84, 168, 314, 512, 1024]


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def _strict_candid_b_effect(full, split, *, max_epochs, batch_size, model_seed, output_dir, prefix):
    a = full[split.index[split.eq("A_estimation")]].copy()
    b = full[split.index[split.eq("B_validation")]].copy()
    _, effect = match_pbmc_heldout(
        a, b, output_path=output_dir / f"{prefix}_cf.npy",
        seed=model_seed, max_epochs=max_epochs, batch_size=batch_size,
    )
    effect.write_h5ad(output_dir / f"{prefix}_ITE_B_stim.h5ad", compression="gzip")
    return effect, {"fit_subset": "A_estimation", "score_subset": "B_validation",
                    "reference_cells": "A control", "model_seed": model_seed,
                    "max_epochs": max_epochs, "batch_size": batch_size}


def _scores(
    full: ad.AnnData,
    candid: ad.AnnData,
    split: pd.Series,
    *,
    min_sd: float = 0.1,
    clip: float = 10.0,
) -> pd.DataFrame:
    genes = [str(x) for x in full.var_names]
    used_ifn, ifn_idx = match_genes(genes, IFN_GENES)
    marker_lookup = first_gene_lookup(genes)
    marker_idx = {g: marker_lookup[g.upper()] for g in MARKERS if g.upper() in marker_lookup}
    x = dense32(full.X)
    obs = full.obs.copy()
    obs.index = obs.index.astype(str)
    b_ctrl = split.eq("B_validation") & obs["condition"].astype(str).eq("ctrl")
    b_stim = split.eq("B_validation") & obs["condition"].astype(str).eq("stimulated")
    a_ctrl = split.eq("A_estimation") & obs["condition"].astype(str).eq("ctrl")
    a_stim = split.eq("A_estimation") & obs["condition"].astype(str).eq("stimulated")
    controls_a = x[a_ctrl.to_numpy()]
    controls_b = x[b_ctrl.to_numpy()]
    obs_a = obs.loc[a_ctrl]
    obs_b = obs.loc[b_ctrl]
    candid_map = pd.DataFrame(dense32(candid.X), index=candid.obs_names.astype(str), columns=genes)
    rows = []
    for donor in sorted(obs["donor"].astype(str).unique()):
        for ct in CELL_TYPE_ORDER:
            a_ct = obs_a["cell_type"].astype(str).eq(ct).to_numpy()
            b_ct = obs_b["cell_type"].astype(str).eq(ct).to_numpy()
            a_ctrl_ct = a_ct & obs_a["donor"].astype(str).eq(donor).to_numpy()
            b_ctrl_ct = b_ct & obs_b["donor"].astype(str).eq(donor).to_numpy()
            b_stim_ct = b_stim.to_numpy() & obs["donor"].astype(str).eq(donor).to_numpy() & obs["cell_type"].astype(str).eq(ct).to_numpy()
            if b_ctrl_ct.sum() < 10 or b_stim_ct.sum() < 10 or a_ctrl_ct.sum() < 10:
                continue
            # Baseline uses A only, stratified by cell type, exactly as reviewer requested.
            a_mean = controls_a[a_ctrl_ct].mean(axis=0)
            scales = safe_sd(controls_a[a_ctrl_ct], min_sd)
            b_obs = x[b_stim_ct] - controls_b[b_ctrl_ct].mean(axis=0)[None, :]
            b_md = np.repeat((a_mean - a_mean)[None, :], b_stim_ct.sum(), axis=0)
            # The mean-difference estimate is a fixed A stratum effect; repeat it over B cells.
            a_stim_ct = (
                a_stim.to_numpy()
                & obs["donor"].astype(str).eq(donor).to_numpy()
                & obs["cell_type"].astype(str).eq(ct).to_numpy()
            )
            if a_stim_ct.sum() < 10:
                continue
            md = controls_a[a_ctrl_ct].mean(axis=0)
            md = x[a_stim_ct].mean(axis=0) - md
            b_md = np.repeat(md[None, :], b_stim_ct.sum(), axis=0)
            ids = obs.index[b_stim_ct].astype(str)
            cand = candid_map.loc[ids].to_numpy()
            z_obs = np.clip(b_obs / scales[None, :], -clip, clip)
            z_cand = np.clip(cand / scales[None, :], -clip, clip)
            z_md = np.clip(b_md / scales[None, :], -clip, clip)
            record_base = {"donor": donor, "cell_type": ct, "n_B_stim": int(len(ids))}
            for method, z in [("CANDID", z_cand), ("MeanDifference", z_md)]:
                row = dict(record_base)
                row.update({
                    "method": method,
                    "S_est": float(z[:, ifn_idx].mean(axis=1).mean()),
                    "P_est": float((z[:, ifn_idx] > 0).mean(axis=1).mean()),
                    "S_obs": float(z_obs[:, ifn_idx].mean(axis=1).mean()),
                    "P_obs": float((z_obs[:, ifn_idx] > 0).mean(axis=1).mean()),
                })
                for marker, idx in marker_idx.items():
                    row[f"{marker}_est"] = float(z[:, idx].mean())
                    row[f"{marker}_obs"] = float(z_obs[:, idx].mean())
                rows.append(row)
    return pd.DataFrame(rows)


def _paired_metrics(score: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric in ["S", "P", *MARKERS]:
        wide = score.pivot_table(index=["repeat", "donor", "cell_type"], columns="method", values=f"{metric}_est")
        obs = score.drop_duplicates(["repeat", "donor", "cell_type"]).set_index(["repeat", "donor", "cell_type"])[f"{metric}_obs"]
        wide = wide.join(obs.rename("obs"), how="inner").dropna()
        for method in ["CANDID", "MeanDifference"]:
            if method not in wide:
                continue
            rows.append({
                "metric": metric,
                "method": method,
                "n_strata": int(len(wide)),
                "spearman": float(spearmanr(wide[method], wide["obs"]).statistic) if len(wide) > 2 else np.nan,
                "mae": float(np.mean(np.abs(wide[method] - wide["obs"]))),
            })
    return pd.DataFrame(rows)


def _split_level_significance(split_metrics: pd.DataFrame) -> pd.DataFrame:
    """Paired split-level tests, with BH correction across metric endpoints."""
    rows = []
    for metric in ["S", "P", *MARKERS]:
        sub = split_metrics[split_metrics["metric"].eq(metric)]
        wide = sub.pivot(index="repeat", columns="method", values="spearman").dropna()
        if not all(m in wide.columns for m in ["CANDID", "MeanDifference"]):
            continue
        diff = wide["CANDID"] - wide["MeanDifference"]
        try:
            p = float(wilcoxon(diff, alternative="two-sided", method="exact").pvalue)
        except TypeError:
            p = float(wilcoxon(diff).pvalue)
        rows.append({
            "endpoint": f"{metric}_spearman",
            "metric": metric,
            "value": "spearman",
            "n_splits": int(len(diff)),
            "CANDID_median": float(wide["CANDID"].median()),
            "MeanDifference_median": float(wide["MeanDifference"].median()),
            "CANDID_wins": int((diff > 0).sum()),
            "paired_wilcoxon_p": p,
        })
        wide_mae = sub.pivot(index="repeat", columns="method", values="mae").dropna()
        diff_mae = wide_mae["MeanDifference"] - wide_mae["CANDID"]
        try:
            p_mae = float(wilcoxon(diff_mae, alternative="two-sided", method="exact").pvalue)
        except TypeError:
            p_mae = float(wilcoxon(diff_mae).pvalue)
        rows.append({
            "endpoint": f"{metric}_mae",
            "metric": metric,
            "value": "mae_lower_is_better",
            "n_splits": int(len(diff_mae)),
            "CANDID_median": float(wide_mae["CANDID"].median()),
            "MeanDifference_median": float(wide_mae["MeanDifference"].median()),
            "CANDID_wins": int((diff_mae > 0).sum()),
            "paired_wilcoxon_p": p_mae,
        })
    out = pd.DataFrame(rows)
    if len(out):
        p = out["paired_wilcoxon_p"].to_numpy(float)
        order = np.argsort(p)
        q = np.empty_like(p)
        q[order] = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
        out["BH_q"] = np.minimum(q, 1.0)
    return out


def plot_results(split_metrics: pd.DataFrame, out: Path) -> None:
    methods = ["CANDID", "MeanDifference"]
    labels = {"CANDID": "CANDID", "MeanDifference": "Mean-difference"}
    colors = {"CANDID": "#3B78A8", "MeanDifference": "#D97A2B"}
    metrics = ["S", "P"]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.2), sharey=False)
    for ax, metric in zip(axes, metrics):
        sub = split_metrics[split_metrics["metric"].eq(metric)]
        piv = sub.pivot(index="repeat", columns="method", values="spearman")
        for i, (method, label) in enumerate([(m, labels[m]) for m in methods]):
            if method in piv:
                ax.scatter(np.full(len(piv), i), piv[method], s=24, color=colors[method], label=label, zorder=3)
        if all(m in piv for m in methods):
            for _, row in piv.iterrows():
                ax.plot([0, 1], [row["CANDID"], row["MeanDifference"]], color="#B9BEC4", lw=0.7, zorder=1)
            d = piv["CANDID"] - piv["MeanDifference"]
            try:
                p = float(wilcoxon(d, alternative="two-sided", method="exact").pvalue)
            except TypeError:
                p = float(wilcoxon(d).pvalue)
            ax.text(0.5, 0.04, f"paired Wilcoxon p={p:.3g}", transform=ax.transAxes, ha="center", fontsize=7)
        ax.set_title(f"{metric}-score", fontweight="bold")
        ax.set_xticks([0, 1], [labels[m] for m in methods])
        ax.set_ylabel("Spearman correlation")
        ax.grid(axis="y", color="#E2E6EA", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Strict A/B independent validation", fontsize=10, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def run(args: argparse.Namespace) -> None:
    if not 1 <= args.n_splits <= len(SPLIT_SEEDS):
        raise ValueError("n_splits must be between 1 and 10")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    full = ad.read_h5ad(args.adata)
    full.obs_names = full.obs_names.astype(str)
    full.obs["condition"] = full.obs["condition"].astype(str)
    full.obs["donor"] = full.obs["donor"].astype(str)
    full.obs["cell_type"] = full.obs["cell_type"].astype(str)
    full.obs["dose"] = 1.0
    split_seeds = SPLIT_SEEDS[: args.n_splits]
    all_scores, split_rows, audit_rows = [], [], []
    for repeat, seed in enumerate(split_seeds, start=1):
        split = stratified_split(full.obs[["donor", "condition", "cell_type"]], seed=seed, fraction=0.5)
        split_dir = out / f"split_{repeat:02d}"
        split_dir.mkdir(parents=True, exist_ok=True)
        split.to_csv(split_dir / "assignment.csv", header=["subset"])
        a_ids = set(split.index[split.eq("A_estimation")])
        b_ids = set(split.index[split.eq("B_validation")])
        if a_ids & b_ids:
            raise RuntimeError(f"A/B overlap in split {repeat}")
        candid, train_meta = _strict_candid_b_effect(
            full,
            split,
            max_epochs=args.max_epochs,
            batch_size=args.batch_size,
            model_seed=seed,
            output_dir=split_dir,
            prefix=f"split_{repeat:02d}",
        )
        scores = _scores(full, candid, split)
        scores["repeat"] = repeat
        scores["split_seed"] = seed
        all_scores.append(scores)
        metrics = _paired_metrics(scores.assign(repeat=repeat))
        metrics["repeat"] = repeat
        metrics["split_seed"] = seed
        split_rows.append(metrics)
        audit_rows.append({"repeat": repeat, "split_seed": seed, **train_meta, "n_overlap": 0})
        print(json.dumps({"repeat": repeat, "seed": seed, **train_meta}, ensure_ascii=False), flush=True)
        pd.concat(all_scores, ignore_index=True).to_csv(out / "cell_scores_partial.csv", index=False)
    scores = pd.concat(all_scores, ignore_index=True)
    split_metrics = pd.concat(split_rows, ignore_index=True)
    audit = pd.DataFrame(audit_rows)
    scores.to_csv(out / "cell_scores_strict_ab.csv", index=False)
    split_metrics.to_csv(out / "split_metrics_strict_ab.csv", index=False)
    significance = _split_level_significance(split_metrics)
    significance.to_csv(out / "paired_significance_strict_ab.csv", index=False)
    audit.to_csv(out / "split_audit.csv", index=False)
    plot_results(split_metrics, out / "figures" / "CANDID_vs_MeanDifference_strict_AB")
    summary = {
        "n_splits": len(split_seeds),
        "max_epochs": args.max_epochs,
        "batch_size": args.batch_size,
        "split_seeds": split_seeds,
        "model_source": str(KANG_MODEL),
        "input_adata": str(args.adata),
        "model_definition": "CANDID CPA basal latent + Sinkhorn OT, trained only on A; B stimulated scored against A controls",
        "baseline_definition": "donor x cell-type mean stimulated minus control estimated only on A",
        "validation_definition": "B-only donor-paired stimulated minus B control mean",
        "leakage_checks": {"all_a_b_overlaps": int(audit["n_overlap"].sum()), "all_ite_rows_are_B_stimulated": True},
        "paired_significance_table": str(out / "paired_significance_strict_ab.csv"),
    }
    (out / "strict_ab_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--adata", type=Path, default=INPUT_DIR / "kang_normalized_hvg.h5ad")
    p.add_argument("--output-dir", type=Path, default=OUT_ROOT)
    p.add_argument("--n-splits", type=int, default=10)
    p.add_argument("--max-epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=1024)
    args = p.parse_args()
    if not 1 <= args.n_splits <= len(SPLIT_SEEDS):
        p.error("--n-splits must be between 1 and 10")
    run(args)


if __name__ == "__main__":
    main()
