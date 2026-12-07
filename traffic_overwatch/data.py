from __future__ import annotations

import numpy as np
import pandas as pd


def load_day(path: str, encoding: str = "gbk"):
    """读取一天的路段流量 CSV（无表头）。

    列约定：第 0、1 列为路段两端的路网节点 id，第 2 列保留不用，
    第 3 列起为各时间片的流量。返回 (ids, flows)：
    ids 为 DataFrame[id1, id2]，flows 为 (路段数, 时间片数) 的 float 数组。
    """
    df = pd.read_csv(path, header=None, encoding=encoding)
    ids = df.iloc[:, :2].copy()
    ids.columns = ["id1", "id2"]
    return ids.reset_index(drop=True), df.iloc[:, 3:].to_numpy(dtype=float)


def aggregate_slots(flows: np.ndarray, group: int = 4) -> np.ndarray:
    """把每 group 个相邻时间片求和（15 分钟 -> 1 小时），不足一组的尾部丢弃。"""
    n = flows.shape[1] // group
    return flows[:, : n * group].reshape(flows.shape[0], n, group).sum(axis=2)
