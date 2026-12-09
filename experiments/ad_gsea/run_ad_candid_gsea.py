#!/usr/bin/env python3
"""Pool-balanced preranked GSEA for the Alzheimer CANDID effect matrix.

The ranking statistic is the median CANDID gene effect within each eligible
AD pooled-library x cell-type stratum, followed by the median across pooled
libraries.  This prevents the largest pooled library from dominating the
ranking and follows the manuscript's pooled-library sensitivity framing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import textwrap
import types
from datetime import date
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/candid_ad_gsea_mpl")
os.environ.setdefault("NUMBA_CACHE_DIR", "/private/tmp/candid_ad_gsea_numba")
os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse


LIBRARIES = {
    "Hallmark": "MSigDB_Hallmark_2020",
    "Reactome": "Reactome_2022",
    "GO_BP": "GO_Biological_Process_2023",
}


def _import_gseapy():
    """Import the manuscript-compatible GSEApy version.

    GSEApy 0.10.x imports bioservices even though prerank does not use it.
    A tiny compatibility shim keeps the analysis independent of BioMart.
    """

    # Preranked GSEA never calls BioMart, so use a stable shim even when an
    # incomplete bioservices installation is present in a temporary path.
    shim = types.ModuleType("bioservices")
    shim.BioServicesError = RuntimeError
    shim.BioMart = object
    sys.modules["bioservices"] = shim
    import gseapy as gp
    return gp


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")


def _dense(matrix) -> np.ndarray:
    if sparse.issparse(matrix):
        matrix = matrix.toarray()
    return np.asarray(matrix, dtype=np.float32)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_gene_sets(gene_set_dir: Path) -> tuple[dict[str, list[str]], pd.DataFrame]:
    gene_set_dir.mkdir(parents=True, exist_ok=True)
    combined: dict[str, list[str]] = {}
    manifest_rows = []

    for collection, library_name in LIBRARIES.items():
        target = gene_set_dir / f"{library_name}.gmt"
        url = (
            "https://maayanlab.cloud/Enrichr/geneSetLibrary"
            f"?mode=text&libraryName={library_name}"
        )
        if not target.exists():
            import requests
            response = requests.get(url, timeout=120)
            response.raise_for_status()
            target.write_bytes(response.content)

        n_sets = 0
        with target.open("r", encoding="utf-8") as handle:
            for line in handle:
                fields = line.rstrip("\n").split("\t")
                if len(fields) < 3:
                    continue
                term = fields[0].strip()
                genes = [item.split(",", 1)[0].strip() for item in fields[2:] if item.strip()]
                if term and genes:
                    combined[f"{collection}::{term}"] = list(dict.fromkeys(genes))
                    n_sets += 1
        manifest_rows.append(
            {
                "collection": collection,
                "library_name": library_name,
                "url": url,
                "download_date": date.today().isoformat(),
                "n_gene_sets": n_sets,
                "sha256": _sha256(target),
                "local_file": str(target),
            }
        )
    return combined, pd.DataFrame(manifest_rows)


def build_pool_balanced_rankings(
    ite: ad.AnnData,
    *,
    celltype_key: str,
    pool_key: str,
    min_cells: int,
    min_pools: int,
) -> tuple[dict[str, pd.Series], pd.DataFrame, pd.DataFrame]:
    missing = [key for key in (celltype_key, pool_key) if key not in ite.obs]
    if missing:
        raise KeyError(f"ITE obs is missing required columns: {missing}")

    matrix = _dense(ite.X)
    genes = ite.var_names.astype(str).to_numpy()
    cell_types = ite.obs[celltype_key].astype(str).to_numpy()
    pools = ite.obs[pool_key].astype(str).to_numpy()

    rankings: dict[str, pd.Series] = {}
    qc_rows = []
    long_rows = []
    for cell_type in sorted(set(cell_types)):
        pool_vectors = []
        eligible_pools = []
        for pool in sorted(set(pools[cell_types == cell_type])):
            mask = (cell_types == cell_type) & (pools == pool)
            n_cells = int(mask.sum())
            eligible = n_cells >= min_cells
            qc_rows.append(
                {
                    "cell_type": cell_type,
                    "pool": pool,
                    "n_cells": n_cells,
                    "eligible": eligible,
                }
            )
            if eligible:
                pool_vectors.append(np.median(matrix[mask], axis=0))
                eligible_pools.append(pool)

        if len(pool_vectors) < min_pools:
            continue
        pool_matrix = np.vstack(pool_vectors)
        rank_values = np.median(pool_matrix, axis=0)
        ranking = pd.Series(rank_values, index=genes, name="rank_score")
        ranking = ranking.groupby(level=0).median().sort_values(ascending=False, kind="mergesort")
        rankings[cell_type] = ranking

        for pool, values in zip(eligible_pools, pool_matrix):
            long_rows.append(
                pd.DataFrame(
                    {
                        "cell_type": cell_type,
                        "pool": pool,
                        "gene": genes,
                        "pool_median_effect": values,
                    }
                )
            )

    if not rankings:
        raise RuntimeError("No cell type passed the pooled-library eligibility thresholds.")
    ranking_long = pd.concat(long_rows, ignore_index=True)
    qc = pd.DataFrame(qc_rows)
    return rankings, ranking_long, qc


def _leading_edge_column(columns) -> str | None:
    candidates = [
        "Lead_genes",
        "ledge_genes",
        "Leading edge",
        "leading_edge",
        "genes",
    ]
    lower = {str(col).lower(): str(col) for col in columns}
    for candidate in candidates:
        if candidate in columns:
            return candidate
        if candidate.lower() in lower:
            return lower[candidate.lower()]
    return None


def run_gsea(
    rankings: dict[str, pd.Series],
    gene_sets: dict[str, list[str]],
    *,
    permutations: int,
    min_size: int,
    max_size: int,
    seed: int,
    processes: int,
) -> pd.DataFrame:
    gp = _import_gseapy()
    rows = []

    collections = sorted({name.split("::", 1)[0] for name in gene_sets})
    for cell_type, ranking in rankings.items():
        rnk = ranking.rename_axis("gene").reset_index(name="score")
        ranked_genes = set(ranking.index)
        for collection in collections:
            collection_sets = {}
            for name, members in gene_sets.items():
                if not name.startswith(collection + "::"):
                    continue
                overlap = ranked_genes.intersection(members)
                if min_size <= len(overlap) <= max_size:
                    collection_sets[name] = list(overlap)
            if not collection_sets:
                continue
            result = gp.prerank(
                rnk=rnk,
                gene_sets=collection_sets,
                permutation_num=permutations,
                weighted_score_type=1,
                min_size=min_size,
                max_size=max_size,
                processes=processes,
                seed=seed,
                outdir=None,
                no_plot=True,
                verbose=False,
            )
            table = result.res2d.reset_index(drop=False)
            term_col = "Term" if "Term" in table.columns else table.columns[0]
            nes_col = next(col for col in ("NES", "nes") if col in table.columns)
            es_col = next((col for col in ("ES", "es") if col in table.columns), None)
            p_col = next((col for col in ("NOM p-val", "pval", "p-value") if col in table.columns), None)
            fdr_col = next((col for col in ("FDR q-val", "fdr", "FDR") if col in table.columns), None)
            edge_col = _leading_edge_column(table.columns)
            size_col = next((col for col in ("Tag %", "matched_size", "gene %") if col in table.columns), None)

            for _, record in table.iterrows():
                full_term = str(record[term_col])
                parsed_collection, pathway = full_term.split("::", 1) if "::" in full_term else (collection, full_term)
                rows.append(
                    {
                        "cell_type": cell_type,
                        "collection": parsed_collection,
                        "pathway": pathway,
                        "ES": float(record[es_col]) if es_col else np.nan,
                        "NES": float(record[nes_col]),
                        "nominal_p": float(record[p_col]) if p_col else np.nan,
                        "FDR": float(record[fdr_col]) if fdr_col else np.nan,
                        "leading_edge_genes": str(record[edge_col]) if edge_col else "",
                        "overlap_summary": str(record[size_col]) if size_col else "",
                    }
                )
    return pd.DataFrame(rows)


def plot_top_pathways(results: pd.DataFrame, output_path: Path, *, top_n: int = 30) -> None:
    significant = results.loc[results["FDR"] < 0.05].copy()
    if significant.empty:
        significant = results.nsmallest(top_n, "FDR").copy()
    else:
        significant = significant.sort_values(["FDR", "NES"], ascending=[True, False]).head(top_n)

    celltype_names = {"mg": "Microglia", "oligo": "Oligodendrocytes", "astro": "Astrocytes", "neuron": "Neurons", "OPC": "OPCs"}
    significant["label"] = [
        textwrap.fill(f"{celltype_names.get(ct, ct)} | {pathway}", width=58)
        for ct, pathway in zip(significant["cell_type"], significant["pathway"])
    ]
    significant = significant.sort_values("NES")
    colors = significant["collection"].map(
        {"Hallmark": "#7B61A8", "Reactome": "#2A7F9E", "GO_BP": "#D07A35"}
    ).fillna("#777777")
    sizes = np.clip(-np.log10(significant["FDR"].clip(lower=1e-6)) * 20, 22, 130)

    fig_h = max(3.4, 0.55 * len(significant) + 1.8)
    fig, ax = plt.subplots(figsize=(10.5, fig_h))
    ax.scatter(significant["NES"], np.arange(len(significant)), s=sizes, c=colors, alpha=0.88, edgecolor="white", linewidth=0.5)
    ax.axvline(0, color="#666666", linewidth=0.8)
    ax.set_yticks(np.arange(len(significant)))
    ax.set_yticklabels(significant["label"], fontsize=8)
    ax.set_xlabel("Normalized enrichment score NES")
    ax.set_title("CANDID Alzheimer pooled-library-balanced preranked GSEA")
    ax.grid(axis="x", color="#DDDDDD", linewidth=0.6)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)

    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker="o", color="w", label=label, markerfacecolor=color, markersize=8)
        for label, color in (("Hallmark", "#7B61A8"), ("Reactome", "#2A7F9E"), ("GO BP", "#D07A35"))
    ]
    ax.legend(handles=handles, frameon=False, loc="lower right")
    for i, (_, record) in enumerate(significant.iterrows()):
        ax.annotate(
            f"FDR={record['FDR']:.3f}",
            (record["NES"], i),
            xytext=(-7 if record["NES"] >= 0 else 7, 0),
            textcoords="offset points",
            ha="right" if record["NES"] >= 0 else "left",
            va="center",
            fontsize=8,
        )
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ite", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gene-set-dir", type=Path, required=True)
    parser.add_argument("--celltype-key", default="cell_type")
    parser.add_argument("--pool-key", default="donor_pool")
    parser.add_argument("--min-cells", type=int, default=20)
    parser.add_argument("--min-pools", type=int, default=2)
    parser.add_argument("--permutations", type=int, default=1000)
    parser.add_argument("--min-size", type=int, default=10)
    parser.add_argument("--max-size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--processes", type=int, default=4)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ite = ad.read_h5ad(args.ite)
    rankings, pool_rankings, qc = build_pool_balanced_rankings(
        ite,
        celltype_key=args.celltype_key,
        pool_key=args.pool_key,
        min_cells=args.min_cells,
        min_pools=args.min_pools,
    )
    qc.to_csv(args.output_dir / "pool_celltype_qc.csv", index=False)
    pool_rankings.to_csv(args.output_dir / "pool_level_gene_effects.csv.gz", index=False)

    ranking_rows = []
    for cell_type, ranking in rankings.items():
        frame = ranking.rename("rank_score").reset_index().rename(columns={"index": "gene"})
        frame.insert(0, "cell_type", cell_type)
        ranking_rows.append(frame)
    pd.concat(ranking_rows, ignore_index=True).to_csv(args.output_dir / "gene_rankings.csv", index=False)

    gene_sets, manifest = download_gene_sets(args.gene_set_dir)
    manifest.to_csv(args.output_dir / "gene_set_manifest.csv", index=False)
    results = run_gsea(
        rankings,
        gene_sets,
        permutations=args.permutations,
        min_size=args.min_size,
        max_size=args.max_size,
        seed=args.seed,
        processes=args.processes,
    )
    results = results.sort_values(["cell_type", "FDR", "NES"], ascending=[True, True, False])
    results.to_csv(args.output_dir / "GSEA_all_results.csv", index=False)
    results.loc[results["FDR"] < 0.05].to_csv(args.output_dir / "GSEA_significant_FDR05.csv", index=False)
    plot_top_pathways(results, args.output_dir / "GSEA_top_pathways.png")

    metadata = {
        "input_ite": str(args.ite.resolve()),
        "input_shape": [int(ite.n_obs), int(ite.n_vars)],
        "celltype_key": args.celltype_key,
        "pool_key": args.pool_key,
        "ranking": "median within eligible pool x cell type, then median across pools",
        "eligible_cell_types": list(rankings),
        "min_cells_per_pool_celltype": args.min_cells,
        "min_eligible_pools": args.min_pools,
        "permutations": args.permutations,
        "min_gene_set_size": args.min_size,
        "max_gene_set_size": args.max_size,
        "seed": args.seed,
        "gene_set_libraries": LIBRARIES,
        "significance_threshold": "FDR < 0.05",
    }
    (args.output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
