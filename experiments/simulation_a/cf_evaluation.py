import anndata
import numpy as np
import pandas as pd
import scanpy as sc
import scib
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

def evaluate_batch(
    sig, adata, obs_label, label, continuity=None,
    sig_obs_names=None, use_pca=True, cluster_key=None,
    asw=True, silhouette=True, graph_conn=True,
    pcr=True, nmi=True, ari=True,
    force_kmeans=False, optimize_for="ari",
    resolution_grid=[0.05], n_neighbors=15,
    max_pcs=50, random_state=42, kmeans_k_range=None,
    return_adata=False):
    """
    同时支持：
    1. 完整细胞 CF 矩阵；
    2. 只包含处理组细胞的 ITE 矩阵。

    sig_obs_names：sig 每一行对应的原始细胞名。
    PCR comparison 和其他 scIB 指标均为越高越好。
    """

    if isinstance(label, str):
        label = [label]

    if not sparse.issparse(sig):
        sig = np.asarray(sig)

    # ---------- 对齐 sig 与 adata ----------
    if sig_obs_names is None:
        if sig.shape[0] != adata.n_obs:
            raise ValueError("sig 行数与 adata 不一致，请提供 sig_obs_names。")
        eval_adata = adata.copy()
    else:
        sig_obs_names = pd.Index(sig_obs_names)

        if len(sig_obs_names) != sig.shape[0]:
            raise ValueError("sig_obs_names 数量与 sig 行数不一致。")

        missing = sig_obs_names.difference(adata.obs_names)
        if len(missing) > 0:
            raise ValueError(f"部分细胞不存在于 adata：{missing[:5].tolist()}")

        eval_adata = adata[sig_obs_names.tolist()].copy()

    newsig = anndata.AnnData(X=sig, obs=eval_adata.obs.copy())
    newsig.obs_names = eval_adata.obs_names.copy()

    # ---------- 构建评估表示 ----------
    n_comps = min(max_pcs, newsig.n_obs - 1, newsig.n_vars - 1)

    if use_pca and newsig.n_vars > 20 and n_comps >= 2:
        sc.pp.pca(
            newsig,
            n_comps=n_comps,
            random_state=random_state
        )
        newsig.obsm["X_eval"] = newsig.obsm["X_pca"].copy()
    else:
        newsig.obsm["X_eval"] = (
            newsig.X.toarray()
            if sparse.issparse(newsig.X)
            else np.asarray(newsig.X)
        )

    use_rep = "X_eval"

    sc.pp.neighbors(
        newsig,
        n_neighbors=min(n_neighbors, newsig.n_obs - 1),
        use_rep=use_rep,
        random_state=random_state
    )

    # ---------- 聚类，用于 ARI 和 NMI ----------
    selected_ari = None
    selected_nmi = None
    if ari or nmi:
        label_key = label[0]
        y_true = newsig.obs[label_key].astype(str).to_numpy()

        if cluster_key is not None:
            if cluster_key not in newsig.obs:
                raise KeyError(f"{cluster_key} 不存在于 newsig.obs。")
        else:
            cluster_key = "custom_cluster"

            if force_kmeans:
                if kmeans_k_range is None:
                    n_true = newsig.obs[label_key].nunique()
                    k_values = range(2, min(newsig.n_obs, n_true + 6))
                else:
                    k_values = list(kmeans_k_range)

                best_score, best_k, clusters = -np.inf, None, None
                for k in k_values:
                    if k < 2 or k >= newsig.n_obs:
                        continue
                    model = KMeans(
                        n_clusters=int(k),
                        n_init=30,
                        random_state=random_state
                    )
                    current = model.fit_predict(newsig.obsm[use_rep])
                    if optimize_for == "nmi":
                        score = normalized_mutual_info_score(y_true, current)
                    else:
                        score = adjusted_rand_score(y_true, current)

                    if score > best_score:
                        best_score = score
                        best_k = int(k)
                        clusters = current.copy()

                if clusters is None:
                    raise ValueError("没有可用的 KMeans 聚类数。")

                newsig.uns["best_kmeans_k"] = best_k
                print(
                    f"最优 KMeans k={best_k}, "
                    f"{optimize_for.upper()}={best_score:.4f}"
                )

            else:
                if resolution_grid is None:
                    resolution_grid = np.arange(0.05, 2.05, 0.05)

                best_score, best_resolution, clusters = -np.inf, None, None

                for resolution in resolution_grid:
                    sc.tl.leiden(
                        newsig,
                        resolution=float(resolution),
                        key_added="_temp_cluster",
                        random_state=random_state
                    )

                    current = newsig.obs["_temp_cluster"].astype(str).to_numpy()

                    if optimize_for == "nmi":
                        score = normalized_mutual_info_score(y_true, current)
                    else:
                        score = adjusted_rand_score(y_true, current)

                    if score > best_score:
                        best_score = score
                        best_resolution = float(resolution)
                        clusters = current.copy()

                newsig.obs.drop(columns="_temp_cluster", inplace=True)
                newsig.uns["best_resolution"] = best_resolution

                print(
                    f"最优 Leiden resolution={best_resolution:.2f}, "
                    f"{optimize_for.upper()}={best_score:.4f}"
                )

            newsig.obs[cluster_key] = pd.Categorical(
                np.asarray(clusters).astype(str)
            )

        newsig.obs[cluster_key] = newsig.obs[cluster_key].astype("category")
        selected_clusters = newsig.obs[cluster_key].astype(str).to_numpy()
        selected_ari = adjusted_rand_score(y_true, selected_clusters)
        selected_nmi = normalized_mutual_info_score(y_true, selected_clusters)

    # ---------- scIB 指标 ----------
    # ITE 中如果只有一个 Groups，PCR 和部分 batch 指标无法计算
    if eval_adata.obs[obs_label].nunique() < 2:
        pcr = False

    for obs_key in [obs_label, label[0]]:
        if obs_key in eval_adata.obs:
            eval_adata.obs[obs_key] = eval_adata.obs[obs_key].astype("category")
        if obs_key in newsig.obs:
            newsig.obs[obs_key] = newsig.obs[obs_key].astype("category")

    metrics = scib.metrics.metrics(
        adata=eval_adata,
        adata_int=newsig,
        batch_key=obs_label,
        label_key=label[0],
        embed=use_rep,
        cluster_key=cluster_key,
        isolated_labels_asw_=asw,
        graph_conn_=graph_conn,
        silhouette_=silhouette,
        nmi_=nmi,
        ari_=ari,
        pcr_=pcr
    )
    rename_map = {}
    drop_metrics = []

    for metric_name in metrics.index:
        name = str(metric_name)
        normalized = name.lower().replace(" ", "").replace("-", "_")

        if "pcr" in normalized:
            rename_map[metric_name] = "PCR"

        if "asw" in normalized:
            if "label" in normalized and "batch" in normalized:
                rename_map[metric_name] = "ASW"
            else:
                drop_metrics.append(metric_name)

    metrics = metrics.drop(index=drop_metrics)
    metrics = metrics.rename(index=rename_map)

    if selected_ari is not None:
        for metric_name in metrics.index:
            if "ari" in str(metric_name).lower():
                metrics.loc[metric_name] = selected_ari
    if selected_nmi is not None:
        for metric_name in metrics.index:
            if "nmi" in str(metric_name).lower():
                metrics.loc[metric_name] = selected_nmi

    return (metrics, newsig) if return_adata else metrics
