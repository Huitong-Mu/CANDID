"""Build the journal figure from the frozen Step 9 paired scores."""
from io import BytesIO
from pathlib import Path
import hashlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from PIL import Image

STEP9 = Path(__import__("os").environ["CANDID_SCGPT_WORKSPACE"]) / "analysis"
OUT = STEP9
ARTWORK = OUT / "Figure_8"
WIDTH_MM, HEIGHT_MM = 178, 122
METRICS = {
    "pearson_delta": ("Pearson Δ", "↑", 1),
    "pearson_de_delta": ("Pearson Δ DE", "↑", 1),
    "MMD2": ("Unbiased MMD²", "↓", -1),
}
MODELS = {
    "random": ("Random", "#DCE3E9"),
    "hard": ("Hard OT", "#E7DBEF"),
    "soft": ("Soft Sampling", "#C0E4DE"),
}
INK, MUTED, ACCENT = "#17232D", "#526374", "#086F61"


def configure_style():
    fonts = Path("/System/Library/Fonts/Supplemental")
    arial = [fonts / "Arial.ttf", fonts / "Arial Bold.ttf"]
    if all(path.is_file() for path in arial):
        for path in arial:
            font_manager.fontManager.addfont(path)
        family = "Arial"
    else:
        family = "DejaVu Sans"
    plt.rcParams.update({
        "font.family": family, "font.size": 8, "axes.labelsize": 8,
        "axes.titlesize": 9, "axes.titleweight": "bold", "axes.linewidth": .65,
        "axes.edgecolor": INK, "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "xtick.major.width": .65, "ytick.major.width": .65,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white",
    })


def panel(ax, letter):
    ax.text(-.16, 1.035, letter, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=11, fontweight="bold", clip_on=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.grid(axis="y", color="#E5EBEF", linewidth=.45)
    ax.set_axisbelow(True)


def plot_boxes(ax, data, metric, means):
    label, arrow, _ = METRICS[metric]
    positions = np.arange(1, 4)
    ax.set_title(f"{label} {arrow}", pad=6)
    boxes = ax.boxplot(
        [data[name] for name in MODELS], positions=positions, widths=.50,
        patch_artist=True, whis=1.5,
        boxprops={"edgecolor": INK, "linewidth": .75},
        medianprops={"color": INK, "linewidth": 1.05},
        whiskerprops={"color": INK, "linewidth": .65},
        capprops={"color": INK, "linewidth": .65},
        flierprops={"marker": "o", "markersize": 2.2, "markeredgewidth": .45,
                    "markeredgecolor": MUTED, "markerfacecolor": "none"},
    )
    for patch, (_, color) in zip(boxes["boxes"], MODELS.values()):
        patch.set_facecolor(color)
    ax.scatter(positions, means, marker="D", s=17, facecolor=INK, edgecolor="white",
               linewidth=.45, zorder=5)
    ax.set_xticks(positions, [label for label, _ in MODELS.values()])
    ax.set_xlim(.45, 3.55)
    ax.tick_params(axis="x", length=0, pad=4)


def plot_mmd_means(ax, means):
    positions = np.arange(len(MODELS))
    reference = means["random"]
    ax.set_title("Unbiased MMD² ↓", pad=6)
    ax.set_axisbelow(True)
    ax.grid(False)
    ax.grid(axis="x", color="#E5EBEF", linewidth=.45)
    ax.set_ylim(2.57, -.80)
    ax.set_xlim(0, .148)
    ax.set_xticks([0, .025, .050, .075, .100, .125],
                  ["0.000", "0.025", "0.050", "0.075", "0.100", "0.125"])
    ax.set_yticks(positions, [label for label, _ in MODELS.values()])
    ax.tick_params(axis="y", length=0, pad=4)
    ax.set_xlabel("Mean unbiased MMD² across perturbations", labelpad=4)
    ax.axvline(reference, ymax=.90, color=MUTED, linewidth=.75, linestyle=(0, (3, 2)), zorder=1)
    ax.barh(positions, means, height=.49, color=[color for _, color in MODELS.values()],
            edgecolor=INK, linewidth=.75, zorder=2)
    ax.text(.5, .985, "Relative change vs. Random", transform=ax.transAxes,
            ha="center", va="top", color=MUTED, fontsize=8)
    for position, model in enumerate(MODELS):
        amount = means[model]
        ax.text(amount - .004, position, f"{amount:.3f}",
                ha="right", va="center", fontweight="bold")
        change = 100 * (amount / reference - 1)
        label = "Reference" if model == "random" else f"{change:+.2f}%".replace("-", "−")
        color = {"random": MUTED, "hard": "#624E75", "soft": ACCENT}[model]
        ax.text(reference + .004, position, label, ha="left", va="center", color=color,
                fontweight="normal" if model == "random" else "bold")


def plot_differences(ax, data, metric, stats):
    _, _, direction = METRICS[metric]
    differences = np.sort((data["soft"] - data["random"]).to_numpy() * direction)
    ranks = np.arange(1, len(differences) + 1)
    positive = differences > 0
    nonpositive = ~positive
    assert int(positive.sum()) == stats.n_improved and len(ranks) == stats.n_pairs
    ax.axhline(0, color=MUTED, linewidth=.65, linestyle=(0, (3, 2)), zorder=2)
    ax.scatter(ranks[nonpositive], differences[nonpositive], s=6.3, facecolors="none",
               edgecolors=MUTED, linewidth=.50, zorder=3)
    ax.scatter(ranks[positive], differences[positive], s=6.3, color=ACCENT,
               linewidth=0, zorder=3)
    ax.set_xlim(-6, len(ranks) + 8)
    ax.set_xticks([1, 100, 200, len(ranks)])
    ax.set_title("MMD² improvement", pad=6)
    ax.set_xlabel("Perturbation rank", labelpad=4)
    ax.set_ylabel("Paired MMD² difference\n(Random − Soft Sampling)", labelpad=5)
    ax.text(.035, .965, f"{stats.n_improved}/{stats.n_pairs} improved ({stats.improved_percent:.1f}%)",
            va="top", ha="left", transform=ax.transAxes, fontsize=8,
            bbox={"boxstyle": "square,pad=.15", "facecolor": "white", "edgecolor": "none"})


def main():
    sources = [STEP9 / name for name in (
        "perturbation_changes.csv", "model_summary.csv", "paired_statistics.csv"
    )]
    original_hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in sources]
    changes, summary, tests = (pd.read_csv(path) for path in sources)
    summary, tests = summary.set_index("metric"), tests.set_index("metric")
    configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4))
    fig.subplots_adjust(left=.105, right=.975, bottom=.17, top=.915, wspace=.37, hspace=.47)
    for ax, letter, metric in zip(axes.flat, "AB", METRICS):
        data = changes.loc[changes.metric.eq(metric)].set_index("perturbation")
        assert data.index.is_unique
        means = data[list(MODELS)].mean()
        assert np.allclose(means, summary.loc[metric, list(MODELS)].astype(float), atol=1e-12)
        panel(ax, letter)
        plot_boxes(ax, data, metric, means)
    axes[0, 0].set_ylabel("Test score", labelpad=5)
    mmd = changes.loc[changes.metric.eq("MMD2")].set_index("perturbation")
    mmd_means = mmd[list(MODELS)].mean()
    assert np.allclose(mmd_means, summary.loc["MMD2", list(MODELS)].astype(float), atol=1e-12)
    bar_ax = axes[1, 0]
    panel(bar_ax, "C")
    left, bottom, width, height = bar_ax.get_position().bounds
    shift = .036
    bar_ax.set_position([left + shift, bottom, width - shift, height])
    bar_ax.texts[0].set_x((-.16 * width - shift) / (width - shift))
    plot_mmd_means(bar_ax, mmd_means)
    panel(axes[1, 1], "D")
    plot_differences(axes[1, 1], mmd, "MMD2", tests.loc["MMD2"])
    fig.legend(handles=[
        Line2D([], [], color=INK, marker="D", linestyle="", markersize=4.3, label="Macro mean (A–B)"),
        Line2D([], [], color=ACCENT, marker="o", linestyle="", markersize=3.9, label="Improved (D)"),
        Line2D([], [], color=MUTED, marker="o", markerfacecolor="none", linestyle="", markersize=3.9,
               label="Not improved (D)"),
    ], loc="lower center", bbox_to_anchor=(.54, .036), ncol=3, frameon=False,
       handletextpad=.34, columnspacing=1.6, fontsize=7.8)

    fig.savefig(ARTWORK.with_suffix(".pdf"), metadata={
        "Title": "Perturbation prediction in Replogle K562",
        "Subject": "Three scGPT models and paired test perturbation differences",
    })
    fig.savefig(ARTWORK.with_suffix(".eps"))
    buffer = BytesIO()
    fig.savefig(buffer, format="tiff", dpi=1200)
    buffer.seek(0)
    with Image.open(buffer) as raster:
        assert raster.getchannel("A").getextrema() == (255, 255)
        raster.convert("RGB").save(ARTWORK.with_suffix(".tif"),
                                   dpi=(1200, 1200), compression="tiff_lzw")
    fig.savefig(ARTWORK.with_name(ARTWORK.name + "_review").with_suffix(".jpg"),
                dpi=220, pil_kwargs={"quality": 94, "subsampling": 0})
    plt.close(fig)
    assert original_hashes == [hashlib.sha256(path.read_bytes()).hexdigest() for path in sources]


if __name__ == "__main__":
    main()
