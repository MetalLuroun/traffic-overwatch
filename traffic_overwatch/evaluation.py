from __future__ import annotations

import pandas as pd


def load_accidents(path: str, encoding: str = "gb2312") -> pd.DataFrame:
    """事故 CSV（无表头）：时间(HH:MM)、地址、纬度、经度。返回增加了 hour 列的表。"""
    df = pd.read_csv(path, names=["time", "address", "lat", "lng"], encoding=encoding)
    df["hour"] = pd.to_datetime(df["time"]).dt.hour
    return df


def nearest_nodes(graph, accidents: pd.DataFrame) -> list:
    """用 osmnx 为每起事故找最近的路网节点（需要安装 requirements-geo.txt）。"""
    import osmnx as ox
    return list(ox.distance.nearest_nodes(graph, X=accidents["lng"].tolist(),
                                          Y=accidents["lat"].tolist()))


def _road_nodes(graph, id1, id2) -> set:
    """一条异常路段“覆盖”的节点：两端节点及其邻居。"""
    nodes = set()
    for n in (id1, id2):
        if n in graph:
            nodes.add(n)
            nodes.update(graph.neighbors(n))
    return nodes


def evaluate(anomalies: pd.DataFrame, accident_nodes: list, accident_hours: list, graph) -> dict:
    """计算精确率与召回率。

    一条异常与一起事故“匹配”：时段相同，且事故最近节点落在异常路段的覆盖节点中。
    精确率 = 命中任意事故的异常数 / 异常总数；召回率 = 被任意异常命中的事故数 / 事故总数。
    """
    covers = [(row.slot, _road_nodes(graph, row.id1, row.id2)) for row in anomalies.itertuples()]
    hit_pred = [False] * len(covers)
    hit_acc = [False] * len(accident_nodes)
    for j, (node, hour) in enumerate(zip(accident_nodes, accident_hours)):
        for i, (slot, nodes) in enumerate(covers):
            if slot == hour and node in nodes:
                hit_pred[i] = hit_acc[j] = True
    n_pred, n_acc = len(covers), len(accident_nodes)
    return {
        "predicted": n_pred,
        "accidents": n_acc,
        "precision": sum(hit_pred) / n_pred if n_pred else 0.0,
        "recall": sum(hit_acc) / n_acc if n_acc else 0.0,
    }
