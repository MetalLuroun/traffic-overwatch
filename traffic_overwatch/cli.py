from __future__ import annotations

import argparse
import os
import sys


def cmd_fetch_map(a):
    import osmnx as ox
    G = ox.graph_from_place(a.place, network_type="drive", which_result=a.which_result)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    ox.save_graphml(G, a.out)
    print("路网已保存:", a.out)


def cmd_detect(a):
    from .pipeline import detect
    scores, anomalies = detect(a.history, a.target, a.clusters, a.components, a.beta, a.threshold)
    os.makedirs(a.out_dir, exist_ok=True)
    import pandas as pd
    pd.DataFrame(scores).to_csv(os.path.join(a.out_dir, "scores.csv"), index=False, header=False)
    anomalies.to_csv(os.path.join(a.out_dir, "anomalies.csv"), index=False)
    print(f"{len(anomalies)} 个异常 (路段, 时段)，结果写入 {a.out_dir}/")


def cmd_evaluate(a):
    import osmnx as ox
    import pandas as pd
    from .evaluation import evaluate, load_accidents, nearest_nodes
    G = ox.load_graphml(a.graph)
    acc = load_accidents(a.accidents)
    result = evaluate(pd.read_csv(a.anomalies), nearest_nodes(G, acc), acc["hour"].tolist(), G)
    for k, v in result.items():
        print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}")


def cmd_map(a):
    import folium
    from .evaluation import load_accidents
    acc = load_accidents(a.accidents)
    m = folium.Map(location=[39.9042, 116.4074], tiles="OpenStreetMap", zoom_start=10)
    for r in acc.itertuples():
        folium.Marker([r.lat, r.lng], popup=f"{r.time} {r.address}",
                      icon=folium.Icon(color="red")).add_to(m)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    m.save(a.out)
    print("地图已保存:", a.out)


def main(argv=None):
    p = argparse.ArgumentParser(prog="traffic_overwatch")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("fetch-map", help="下载路网（只需运行一次）")
    s.add_argument("--place", default="Beijing, China")
    s.add_argument("--which-result", type=int, default=2)
    s.add_argument("--out", default="data/BeijingStreetMap.graphml")
    s.set_defaults(fn=cmd_fetch_map)

    s = sub.add_parser("detect", help="对目标日做异常检测")
    s.add_argument("--history", nargs="+", required=True, help="历史各天的流量 CSV")
    s.add_argument("--target", required=True, help="待检测日的流量 CSV")
    s.add_argument("--clusters", type=int, default=250)
    s.add_argument("--components", type=int, default=3)
    s.add_argument("--beta", type=float, default=1.0, help="邻居得分权重，余下给历史得分")
    s.add_argument("--threshold", type=float, default=0.025)
    s.add_argument("--out-dir", default="output")
    s.set_defaults(fn=cmd_detect)

    s = sub.add_parser("evaluate", help="用真实事故评估 detect 的结果")
    s.add_argument("--anomalies", default="output/anomalies.csv")
    s.add_argument("--accidents", required=True)
    s.add_argument("--graph", default="data/BeijingStreetMap.graphml")
    s.set_defaults(fn=cmd_evaluate)

    s = sub.add_parser("map", help="把事故点画到地图上")
    s.add_argument("--accidents", required=True)
    s.add_argument("--out", default="output/accidents_map.html")
    s.set_defaults(fn=cmd_map)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
