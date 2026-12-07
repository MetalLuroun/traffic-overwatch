from __future__ import annotations

import numpy as np
from scipy.stats import norm
from sklearn.cluster import KMeans
from sklearn.decomposition import NMF

MIN_STD = 1e-6  # 避免标准差为 0 时分布退化


def nmf_embed(X: np.ndarray, n_components: int = 3) -> np.ndarray:
    """用 NMF 把每条路段的日流量曲线压缩成 n_components 维特征。"""
    model = NMF(n_components=n_components, random_state=0, init="nndsvd", max_iter=500)
    return model.fit_transform(X)


def cluster_roads(features: np.ndarray, n_clusters: int, seed: int = 0) -> np.ndarray:
    n_clusters = min(n_clusters, len(features))
    return KMeans(n_clusters=n_clusters, random_state=seed, n_init=10).fit_predict(features)


def cluster_scores(X: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """邻居得分：把每个路段与同簇路段在同一时段的流量分布比较。

    对每个簇、每个时段拟合正态分布，得分是该路段流量的累积概率（CDF）。
    得分越接近 0，说明流量相对同类路段异常偏低。
    """
    mean = np.zeros_like(X)
    std = np.zeros_like(X)
    for c in np.unique(labels):
        rows = labels == c
        mean[rows] = X[rows].mean(axis=0)
        std[rows] = X[rows].std(axis=0)
    return norm.cdf(X, loc=mean, scale=np.maximum(std, MIN_STD))


def history_scores(X: np.ndarray, history: list[np.ndarray]) -> np.ndarray:
    """历史得分：把每个路段与自己在历史各天同一时段的流量分布比较。"""
    stack = np.stack(history)
    return norm.cdf(X, loc=stack.mean(axis=0), scale=np.maximum(stack.std(axis=0), MIN_STD))


def combine(neighbor: np.ndarray, hist: np.ndarray, beta: float = 1.0) -> np.ndarray:
    """总得分 = beta * 邻居得分 + (1 - beta) * 历史得分。"""
    return beta * neighbor + (1 - beta) * hist
