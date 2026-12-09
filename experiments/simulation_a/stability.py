import importlib.util
import os
import sys
import argparse
from pathlib import Path

os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
os.environ.setdefault("NUMBA_CACHE_DIR", "/private/tmp/numba-cache")
os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/matplotlib-cache")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "True")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler


BENCH_DIR = CF_DIR = ITE_DIR = METRIC_DIR = FIG_DIR = None
benchmark = None


SELECTED = [0, 5, 8, 12, 14]
OBS_LABEL = "Groups"
CF_LABEL_KEY = "group"
ITE_LABEL_KEY = "Response_state"


def dense(x):
    return x.toarray() if sparse.issparse(x) else np.asarray(x)


def get_metric(metrics, name):
    series = metrics.iloc[:, 0] if isinstance(metrics, pd.DataFrame) else metrics
    for idx in series.index:
        if str(idx).lower() == name.lower():
            return float(series.loc[idx])
    for idx in series.index:
        if name.lower() in str(idx).lower():
            return float(series.loc[idx])
    return np.nan


def clean_adata(adata):
    adata.obs_names_make_unique()
    adata.var_names_make_unique()
    for key in (OBS_LABEL, CF_LABEL_KEY, ITE_LABEL_KEY):
        if key in adata.obs:
            adata.obs[key] = adata.obs[key].astype(str).astype("category")
    return adata


def align_obs_names(te, adata, preferred_group="2"):
    te_names = pd.Index(te.obs_names.astype(str))
    adata_names = pd.Index(adata.obs_names.astype(str))
    if len(te_names.difference(adata_names)) == 0:
        return te.obs_names
    if preferred_group is not None and OBS_LABEL in adata.obs:
        mask = adata.obs[OBS_LABEL].astype(str).eq(str(preferred_group)).to_numpy()
        if int(mask.sum()) == te.n_obs:
            return adata.obs_names[mask]
    if te.n_obs == adata.n_obs:
        return adata.obs_names
    raise ValueError(f"Cannot align ITE object with adata; ITE n_obs={te.n_obs}, adata n_obs={adata.n_obs}")


def ite_representation(te, method):
    if method == "CANDID":
        for key in ("X_ite_ari", "X_ari"):
            if key in te.obsm:
                return np.asarray(te.obsm[key], dtype=np.float32)
    x = dense(te.X).astype(np.float32, copy=False)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    x = StandardScaler().fit_transform(x)
    n_comps = min(15, x.shape[0] - 1, x.shape[1] - 1)
    if n_comps >= 2:
        x = PCA(n_components=n_comps, random_state=42).fit_transform(x)
        x = StandardScaler().fit_transform(x)
    return np.asarray(x, dtype=np.float32)


def kmeans_ari_nmi(sig, labels):
    labels = pd.Series(labels).astype("object").where(pd.Series(labels).notna(), "missing").astype(str).to_numpy()
    if len(set(labels)) < 2:
        return np.nan, np.nan
    best_ari, best_nmi = -np.inf, np.nan
    for k in range(2, min(9, sig.shape[0])):
        clusters = KMeans(n_clusters=k, n_init=30, random_state=42).fit_predict(sig)
        ari = adjusted_rand_score(labels, clusters)
        nmi = normalized_mutual_info_score(labels, clusters)
        if ari > best_ari:
            best_ari, best_nmi = float(ari), float(nmi)
    return best_ari, best_nmi


def evaluate_cf():
    patterns = {
        "cellOT": "cellot_adata{i}_cf.npy",
        "contrastiveVI": "contrastiveVI_adata{i}_cf.npy",
        "CINEMA-OT": "cinemaot_adata{i}_cf.npy",
        "CANDID": "CANDID_adata{i}_cf.npy",
    }
    rows, errors = [], []
    for i in SELECTED:
        adata = clean_adata(ad.read_h5ad(BENCH_DIR / f"adata{i}.h5ad"))
        for method, pattern in patterns.items():
            path = CF_DIR / pattern.format(i=i)
            try:
                sig = np.load(path)
                metrics = benchmark.evaluate_batch(
                    sig=sig,
                    adata=adata,
                    obs_label=OBS_LABEL,
                    label=[CF_LABEL_KEY],
                    continuity=[False],
                    use_pca=True,
                    pcr=True,
                    asw=False,
                    silhouette=True,
                    graph_conn=False,
                    ari=False,
                    nmi=False,
                    random_state=42,
                )
                rows.append({
                    "adata": f"adata{i}",
                    "method": method,
                    "ASW": get_metric(metrics, "ASW"),
                    "PCR": get_metric(metrics, "PCR"),
                })
            except Exception as exc:
                errors.append({"kind": "CF", "adata": f"adata{i}", "method": method, "error": repr(exc)})
    return pd.DataFrame(rows), errors


def evaluate_ite():
    patterns = {
        "contrastiveVI": ("contrastiveVI_adata{i}_salient_embedding.h5ad", "2"),
        "CINEMA-OT": ("cinemaot_adata{i}_ite.h5ad", "2"),
        "CPA": ("CPA_adata{i}_ite.h5ad", "2"),
        "CANDID": ("CANDID_adata{i}_ite.h5ad", "2"),
    }
    rows, errors = [], []
    for i in SELECTED:
        adata = clean_adata(ad.read_h5ad(BENCH_DIR / f"adata{i}.h5ad"))
        for method, (pattern, preferred_group) in patterns.items():
            path = ITE_DIR / pattern.format(i=i)
            try:
                te = clean_adata(ad.read_h5ad(path))
                if te.n_obs == adata.n_obs and preferred_group is not None:
                    group_mask = adata.obs[OBS_LABEL].astype(str).eq(str(preferred_group)).to_numpy()
                    te = te[group_mask].copy()
                obs_names = align_obs_names(te, adata, preferred_group=preferred_group)
                sig = ite_representation(te, method)
                labels = adata[list(obs_names)].obs[ITE_LABEL_KEY].to_numpy()
                ari, nmi = kmeans_ari_nmi(sig, labels)
                rows.append({
                    "adata": f"adata{i}",
                    "method": method,
                    "ITE ARI": ari,
                    "ITE NMI": nmi,
                })
            except Exception as exc:
                errors.append({"kind": "ITE", "adata": f"adata{i}", "method": method, "error": repr(exc)})
    return pd.DataFrame(rows), errors


def plot_boxplots(cf_df, ite_df):
    cf_df = cf_df[~cf_df["method"].eq("CPA")].copy()
    cf_order = ["cellOT", "contrastiveVI", "CINEMA-OT", "CANDID"]
    ite_order = ["contrastiveVI", "CINEMA-OT", "CPA", "CANDID"]
    palette = {
        "cellOT": "#4E79A7",
        "contrastiveVI": "#F28E2B",
        "CINEMA-OT": "#59A14F",
        "CPA": "#B07AA1",
        "CANDID": "#E15759",
    }
    cf_long = cf_df.melt(id_vars=["adata", "method"], value_vars=["ASW", "PCR"], var_name="metric", value_name="score")
    ite_long = ite_df.melt(id_vars=["adata", "method"], value_vars=["ITE ARI", "ITE NMI"], var_name="metric", value_name="score")
    panels = [("ASW", cf_long, cf_order), ("PCR", cf_long, cf_order), ("ITE ARI", ite_long, ite_order), ("ITE NMI", ite_long, ite_order)]
    panel_titles = {
        "ASW": "ASW",
        "PCR": "Adjusted PCR",
        "ITE ARI": "Effect ARI",
        "ITE NMI": "Effect NMI",
    }
    tick_labels = {
        "cellOT": "CellOT",
        "contrastiveVI": "contrastiveVI",
        "CINEMA-OT": "CINEMA-OT",
        "CPA": "CPA",
        "CANDID": "CANDID",
    }
    metric_limits = {
        "ASW": (0.35, 1.02),
        "PCR": (-0.03, 1.03),
        "ITE ARI": (-0.03, 1.03),
        "ITE NMI": (-0.03, 1.03),
    }
    # Bioinformatics-style double-column figure: ~174 mm wide, balanced height.
    # Increase figsize height or metric_limits padding here if the boxes need more room.
    with plt.rc_context({
        "font.family": "Arial",
        "font.size": 8,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.8,
    }):
        fig, axes = plt.subplots(2, 2, figsize=(6.85, 6.25), dpi=600)
        for ax, (metric, data, order) in zip(axes.ravel(), panels):
            sub = data[data["metric"].eq(metric)].dropna()
            order = [m for m in order if m in set(sub["method"])]
            sns.boxplot(
                data=sub,
                x="method",
                y="score",
                hue="method",
                order=order,
                hue_order=order,
                palette=palette,
                width=0.72,
                linewidth=1.1,
                fliersize=0,
                saturation=0.95,
                legend=False,
                ax=ax,
            )
            sns.stripplot(
                data=sub,
                x="method",
                y="score",
                order=order,
                color="#222222",
                size=2.7,
                alpha=0.65,
                jitter=0.16,
                ax=ax,
            )
            ax.set_title(panel_titles.get(metric, metric), pad=7)
            ax.set_xlabel("")
            ax.set_ylabel("Score")
            ax.set_ylim(metric_limits[metric])
            ax.set_xticks(range(len(order)))
            ax.set_xticklabels([tick_labels[m] for m in order], rotation=45, ha="right", rotation_mode="anchor")
            ax.set_yticks(np.linspace(0, 1, 6))
            ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
            ax.set_axisbelow(True)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_linewidth(0.8)
            ax.spines["bottom"].set_linewidth(0.8)
            ax.tick_params(axis="both", width=0.8, length=3)
        plt.subplots_adjust(left=0.08, right=0.995, bottom=0.15, top=0.94, wspace=0.28, hspace=0.52)
    png = FIG_DIR / "Figure_9.png"
    pdf = FIG_DIR / "Figure_9.pdf"
    svg = FIG_DIR / "Figure_9.svg"
    tiff = FIG_DIR / "Figure_9.tiff"
    fig.savefig(png, bbox_inches="tight", dpi=600)
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(svg, bbox_inches="tight")
    fig.savefig(tiff, bbox_inches="tight", dpi=600)
    plt.close(fig)
    return png, pdf


def rank_check(cf_df, ite_df):
    rows = []
    for metric in ["ASW", "PCR"]:
        means = cf_df.groupby("method")[metric].mean().sort_values(ascending=False)
        rows.append({"metric": metric, "top_method": means.index[0], "CANDID_mean": means.get("CANDID", np.nan), "top_mean": means.iloc[0], "CANDID_is_best": means.index[0] == "CANDID"})
    for metric in ["ITE ARI", "ITE NMI"]:
        means = ite_df.groupby("method")[metric].mean().sort_values(ascending=False)
        rows.append({"metric": metric, "top_method": means.index[0], "CANDID_mean": means.get("CANDID", np.nan), "top_mean": means.iloc[0], "CANDID_is_best": means.index[0] == "CANDID"})
    return pd.DataFrame(rows)


def train_selected(data_dir, out_dir):
    """Run the five historical CANDID training profiles for Dataset A."""
    from CANDID_runner import run_candid
    profiles = {0: "simulation_a_200", 5: "legacy", 8: "simulation_a_200",
                12: "simulation_a_200", 14: "simulation_a"}
    for index in SELECTED:
        run_candid(
            adata_path=Path(data_dir) / f"adata{index}.h5ad", out_dir=Path(out_dir),
            obs_label="Groups", ref_label="1", expr_label="2", preweight_label="group",
            max_epochs=None, latent_dim=40, tag=f"adata{index}", profile=profiles[index],
        )


def run(*, data_dir, cf_dir, ite_dir, out_dir, plot_only=False, reference_dir=None):
    global BENCH_DIR, CF_DIR, ITE_DIR, METRIC_DIR, FIG_DIR, benchmark
    BENCH_DIR, CF_DIR, ITE_DIR = Path(data_dir), Path(cf_dir), Path(ite_dir)
    METRIC_DIR = FIG_DIR = Path(out_dir)
    METRIC_DIR.mkdir(parents=True, exist_ok=True)
    if plot_only:
        reference = Path(reference_dir) if reference_dir else METRIC_DIR
        cf_df = pd.read_csv(reference / "selected_cf_ASW_PCR_results.csv")
        ite_df = pd.read_csv(reference / "selected_ite_ARI_NMI_results.csv")
        errors = []
    else:
        spec = importlib.util.spec_from_file_location("figure9_cf", Path(__file__).with_name("cf_evaluation.py"))
        benchmark = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(benchmark)
        cf_df, cf_errors = evaluate_cf()
        ite_df, ite_errors = evaluate_ite()
        errors = cf_errors + ite_errors
        if errors:
            raise RuntimeError(f"Figure 9 evaluation failed: {errors}")
    cf_df.to_csv(METRIC_DIR / "selected_cf_ASW_PCR_results.csv", index=False)
    ite_df.to_csv(METRIC_DIR / "selected_ite_ARI_NMI_results.csv", index=False)
    rank_check(cf_df, ite_df).to_csv(METRIC_DIR / "selected_candid_rank_check.csv", index=False)
    plot_boxplots(cf_df, ite_df)
    return cf_df, ite_df


def main():
    parser = argparse.ArgumentParser(description="Dataset A stability evaluation and Figure 9.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--cf-dir", type=Path, required=True)
    parser.add_argument("--ite-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--reference-dir", type=Path)
    args = parser.parse_args()
    run(**vars(args))


if __name__ == "__main__":
    main()
