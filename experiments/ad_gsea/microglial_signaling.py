#!/usr/bin/env python3
"""Create publication-ready Supplementary Figure S9 from saved AD GSEA results."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
GENE_SETS = ROOT / "gene_sets" / "GO_Biological_Process_2023.gmt"
OUTPUT = ROOT / "figures"

TARGET_TERM = (
    "Phospholipase C-activating G Protein-Coupled Receptor "
    "Signaling Pathway (GO:0007200)"
)
LEADING_EDGE = ["CX3CR1", "P2RY12", "LPAR6"]
POOLS = ["AD1_AD2", "AD3_AD4", "AD5_AD6"]
POOL_LABELS = ["AD1/2", "AD3/4", "AD5/6"]

# Bioinformatics double-column width: 178 mm.
MM_TO_INCH = 1 / 25.4
FIGURE_WIDTH = 178 * MM_TO_INCH
FIGURE_HEIGHT = 96 * MM_TO_INCH


def load_gene_set(path: Path, term: str) -> set[str]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if fields and fields[0] == term:
                return {gene for gene in fields[2:] if gene}
    raise KeyError(f"Gene set not found: {term}")


def calculate_running_enrichment(
    ranking: pd.DataFrame, gene_set: set[str]
) -> tuple[np.ndarray, np.ndarray]:
    genes = ranking["gene"].astype(str).to_numpy()
    scores = ranking["rank_score"].to_numpy(dtype=float)
    hits = np.isin(genes, list(gene_set))
    n_hits = int(hits.sum())
    if n_hits == 0 or n_hits == len(genes):
        raise ValueError("The selected gene set cannot produce an enrichment score.")

    hit_weights = np.abs(scores) * hits
    increments = np.where(
        hits,
        hit_weights / hit_weights.sum(),
        -1.0 / (len(genes) - n_hits),
    )
    return np.cumsum(increments), hits


def main() -> None:
    import argparse
    global RESULTS, GENE_SETS, OUTPUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--gene-sets", type=Path, default=GENE_SETS)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    RESULTS, GENE_SETS, OUTPUT = args.results, args.gene_sets, args.output_dir
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rankings = pd.read_csv(RESULTS / "gene_rankings.csv")
    ranking = (
        rankings.loc[rankings["cell_type"] == "mg", ["gene", "rank_score"]]
        .sort_values("rank_score", ascending=False, kind="mergesort")
        .reset_index(drop=True)
    )
    gene_set = load_gene_set(GENE_SETS, TARGET_TERM)
    running_es, hits = calculate_running_enrichment(ranking, gene_set)

    significant = pd.read_csv(RESULTS / "GSEA_significant_FDR05.csv")
    target_result = significant.loc[
        (significant["cell_type"] == "mg")
        & significant["pathway"].eq(TARGET_TERM)
    ].iloc[0]

    pool_effects = pd.read_csv(RESULTS / "pool_level_gene_effects.csv.gz")
    heatmap = (
        pool_effects.loc[
            (pool_effects["cell_type"] == "mg")
            & pool_effects["gene"].isin(LEADING_EDGE)
            & pool_effects["pool"].isin(POOLS)
        ]
        .pivot(index="gene", columns="pool", values="pool_median_effect")
        .reindex(index=LEADING_EDGE, columns=POOLS)
    )
    if heatmap.isna().any().any():
        raise ValueError("Cross-pool heatmap contains missing values.")

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.5,
            "axes.titlesize": 8.5,
            "axes.labelsize": 7.5,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )

    fig = plt.figure(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT), constrained_layout=False)
    outer = fig.add_gridspec(
        1,
        2,
        left=0.08,
        right=0.91,
        bottom=0.17,
        top=0.77,
        wspace=0.32,
        width_ratios=[1.25, 1.0],
    )
    left = outer[0].subgridspec(2, 1, height_ratios=[5.2, 0.75], hspace=0.03)
    ax_es = fig.add_subplot(left[0])
    ax_hits = fig.add_subplot(left[1], sharex=ax_es)
    ax_heat = fig.add_subplot(outer[1])

    blue = "#2F6FAE"
    gold = "#B97635"
    dark_gold = "#7F4A1D"
    neutral = "#5A5A5A"
    x = np.arange(len(ranking))

    ax_es.plot(x, running_es, color=blue, linewidth=1.8)
    ax_es.axhline(0, color="#8A8A8A", linewidth=0.7)
    minimum_index = int(np.argmin(running_es))
    ax_es.scatter(
        [minimum_index],
        [running_es[minimum_index]],
        s=18,
        color=blue,
        edgecolor="white",
        linewidth=0.5,
        zorder=3,
    )
    ax_es.set_ylim(min(-1.02, running_es.min() - 0.06), 0.08)
    ax_es.set_ylabel("Running enrichment score")
    ax_es.tick_params(axis="x", bottom=False, labelbottom=False)
    ax_es.spines[["top", "right"]].set_visible(False)
    ax_es.text(
        0.03,
        0.08,
        f"NES = {target_result['NES']:.2f}\nFDR = {target_result['FDR']:.3f}",
        transform=ax_es.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.2,
        color=neutral,
    )

    hit_positions = np.flatnonzero(hits)
    ranked_genes = ranking["gene"].astype(str).to_numpy()
    leading_positions = np.flatnonzero(np.isin(ranked_genes, LEADING_EDGE))
    ax_hits.vlines(hit_positions, 0.15, 0.85, color=gold, linewidth=0.7)
    ax_hits.vlines(leading_positions, 0.05, 0.95, color=dark_gold, linewidth=1.2)
    ax_hits.set_ylim(0, 1)
    ax_hits.set_yticks([])
    ax_hits.set_xlim(0, len(ranking) - 1)
    ax_hits.set_xticks([0, len(ranking) - 1], ["Positive effect", "Negative effect"])
    ax_hits.set_xlabel("Ranked genes", labelpad=-1)
    ax_hits.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax_hits.tick_params(axis="x", length=0, pad=1.5)

    values = heatmap.to_numpy()
    image = ax_heat.imshow(
        values,
        cmap="Blues_r",
        vmin=-2.6,
        vmax=-1.0,
        aspect="equal",
        interpolation="nearest",
    )
    ax_heat.set_xticks(np.arange(len(POOL_LABELS)), POOL_LABELS)
    ax_heat.set_yticks(np.arange(len(LEADING_EDGE)), LEADING_EDGE)
    ax_heat.tick_params(axis="x", top=True, bottom=False, labeltop=True, labelbottom=False, length=0, pad=5)
    ax_heat.tick_params(axis="y", length=0, pad=5)
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            ax_heat.text(
                col,
                row,
                f"{values[row, col]:.2f}",
                ha="center",
                va="center",
                color="#222222" if values[row, col] > -1.75 else "white",
                fontsize=7.4,
                fontweight="bold",
            )
    ax_heat.set_xticks(np.arange(-0.5, values.shape[1], 1), minor=True)
    ax_heat.set_yticks(np.arange(-0.5, values.shape[0], 1), minor=True)
    ax_heat.grid(which="minor", color="white", linewidth=2.2)
    ax_heat.tick_params(which="minor", bottom=False, left=False)
    for spine in ax_heat.spines.values():
        spine.set_visible(False)

    colorbar = fig.colorbar(image, ax=ax_heat, fraction=0.042, pad=0.035)
    colorbar.set_label("Median CANDID effect", labelpad=4)
    colorbar.set_ticks([-2.5, -2.0, -1.5, -1.0])
    colorbar.outline.set_linewidth(0.5)

    fig.suptitle(
        "Microglial GPCR–PLC pathway enrichment and cross-pool consistency",
        x=0.5,
        y=0.955,
        fontsize=10.5,
        fontweight="bold",
    )
    fig.text(0.02, 0.81, "A", fontsize=10, fontweight="bold", ha="left", va="center")
    fig.text(0.545, 0.81, "B", fontsize=10, fontweight="bold", ha="left", va="center")
    fig.text(0.052, 0.81, "Microglial GPCR–PLC GSEA", fontsize=8.5, fontweight="bold", ha="left", va="center")
    fig.text(0.577, 0.81, "Cross-pool gene consistency", fontsize=8.5, fontweight="bold", ha="left", va="center")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    stem = OUTPUT / "Supplementary_Figure_S9_AD_GSEA"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches=None)
    fig.savefig(stem.with_suffix(".png"), dpi=350, bbox_inches=None)
    tif_path = stem.with_suffix(".tif")
    fig.savefig(
        tif_path,
        dpi=350,
        bbox_inches=None,
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(fig)

    # Production TIFFs should not contain an alpha channel.
    with Image.open(tif_path) as tif_image:
        rgb_image = tif_image.convert("RGB")
        rgb_image.save(tif_path, compression="tiff_lzw", dpi=(350, 350))

    print(f"Saved {stem.with_suffix('.pdf')}")
    print(f"Saved {stem.with_suffix('.png')}")
    print(f"Saved {tif_path}")
    print(f"Running ES minimum: {running_es.min():.9f}")


if __name__ == "__main__":
    main()
