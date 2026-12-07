from __future__ import annotations

import numpy as np
import pandas as pd

from . import scoring
from .data import aggregate_slots, load_day


def detect(history_paths: list[str], target_path: str, n_clusters: int = 250,
           n_components: int = 3, beta: float = 1.0, threshold: float = 0.025,
           slot_group: int = 4):
    """对 target 这一天做异常检测。

    1. 对历史各天按 slot_group 合并时段，取平均流量做 NMF 降维 + KMeans 聚类；
    2. 计算邻居得分（同簇对比）与历史得分（自身历史对比），按 beta 加权；
    3. 得分低于 threshold 的 (路段, 时段) 即为异常。
    返回 (scores, anomalies)：scores 为 路段×时段 得分矩阵，
    anomalies 为 DataFrame[id1, id2, slot, score]。
    """
    if not history_paths:
        raise ValueError("至少需要一天历史数据")
    history = [aggregate_slots(load_day(p)[1], slot_group) for p in history_paths]
    ids, raw = load_day(target_path)
    target = aggregate_slots(raw, slot_group)

    labels = scoring.cluster_roads(scoring.nmf_embed(np.mean(history, axis=0), n_components),
                                   n_clusters)
    scores = scoring.combine(scoring.cluster_scores(target, labels),
                             scoring.history_scores(target, history), beta)
    return scores, find_anomalies(ids, scores, threshold)


def find_anomalies(ids: pd.DataFrame, scores: np.ndarray, threshold: float) -> pd.DataFrame:
    road, slot = np.where(scores < threshold)
    out = ids.iloc[road].reset_index(drop=True)
    out["slot"] = slot
    out["score"] = scores[road, slot]
    return out
