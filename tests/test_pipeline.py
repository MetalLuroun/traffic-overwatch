import networkx as nx
import numpy as np
import pandas as pd

from traffic_overwatch.data import aggregate_slots, load_day
from traffic_overwatch.evaluation import evaluate
from traffic_overwatch.pipeline import detect

ROADS, SLOTS = 60, 96


def make_day(rng, anomaly=None):
    t = np.arange(SLOTS)
    even = (np.arange(ROADS) % 2 == 0)[:, None]
    base = np.where(even, 50 + 40 * np.sin(t / 15) ** 2, 80 + 30 * np.cos(t / 10) ** 2)
    flows = base * (1 + 0.05 * rng.standard_normal((ROADS, SLOTS)))
    if anomaly:
        road, slot = anomaly
        flows[road, slot * 4:(slot + 1) * 4] = 0  # 该路段该小时流量骤降
    return flows


def write_day(path, flows):
    meta = np.column_stack([np.arange(ROADS), np.arange(ROADS) + 1000, np.zeros(ROADS)])
    pd.DataFrame(np.hstack([meta, flows])).to_csv(path, header=False, index=False, encoding="gbk")


def test_aggregate_slots():
    x = np.arange(8, dtype=float).reshape(1, 8)
    assert aggregate_slots(x, 4).tolist() == [[6.0, 22.0]]
    assert aggregate_slots(np.ones((2, 10)), 4).shape == (2, 2)


def test_load_day(tmp_path):
    rng = np.random.default_rng(0)
    p = tmp_path / "d.csv"
    write_day(p, make_day(rng))
    ids, flows = load_day(str(p))
    assert flows.shape == (ROADS, SLOTS) and ids["id2"][0] == 1000


def test_detect_finds_planted_anomaly(tmp_path):
    rng = np.random.default_rng(1)
    hist = []
    for d in range(6):
        p = tmp_path / f"h{d}.csv"
        write_day(p, make_day(rng))
        hist.append(str(p))
    target = tmp_path / "t.csv"
    write_day(target, make_day(rng, anomaly=(5, 10)))

    for beta in (1.0, 0.5):
        scores, anomalies = detect(hist, str(target), n_clusters=4, beta=beta, threshold=0.01)
        assert scores.shape == (ROADS, 24)
        hit = anomalies[(anomalies.id1 == 5) & (anomalies.slot == 10)]
        assert len(hit) == 1


def test_detect_requires_history(tmp_path):
    try:
        detect([], "x.csv")
    except ValueError:
        return
    raise AssertionError("应当拒绝空历史")


def test_evaluate_precision_recall():
    G = nx.MultiDiGraph([(1, 2), (2, 3), (7, 8)])
    anomalies = pd.DataFrame({"id1": [1, 7], "id2": [2, 8], "slot": [10, 3]})
    # 事故1：节点3在时段10，属于异常(1,2)的邻居 -> 命中；事故2：节点99无匹配
    r = evaluate(anomalies, [3, 99], [10, 10], G)
    assert r["precision"] == 0.5 and r["recall"] == 0.5
    assert evaluate(anomalies.iloc[0:0], [3], [10], G)["precision"] == 0.0
