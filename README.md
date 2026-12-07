# Traffic Overwatch

基于路段流量的**交通异常检测**：找出北京路网中“流量异常偏低”的 (路段, 时段)，
并用真实交通事故数据评估这些异常能否对应上事故。

> 2020 年 DataSciCamp 数据挖掘寒假营项目，后来重构为可复用的命令行工具。

## 方法

1. **聚类**：取历史各天的平均流量，用 NMF 把每条路段的日流量曲线降到 3 维，再用 KMeans 把行为相似的路段分成若干簇。
2. **邻居得分**：对每个簇、每个时段拟合正态分布，路段流量在其中的累积概率即得分；越接近 0 越异常。
3. **历史得分**：同理，但与该路段自己在历史各天同一时段的分布比较。
4. **总得分** = `beta × 邻居得分 + (1 − beta) × 历史得分`，低于阈值（默认 0.025）判为异常。
5. **评估**：把事故位置匹配到最近的路网节点，若落在某条异常路段的两端或其邻居节点上、且时段相同，则算命中，给出精确率与召回率。

## 安装

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-geo.txt   # 仅评估与画地图需要
pytest
```

## 数据

仓库**不包含**数据（体积大，也不应入库），请自行放到 `data/` 下：

- **流量数据**：每天一个 CSV，无表头，GBK 编码。第 0、1 列是路段两端的路网节点 id，第 2 列保留，第 3 列起是各 15 分钟时间片的流量（共 96 列）。
- **事故数据**：无表头 CSV，GB2312 编码，列为 `时间(HH:MM)、地址、纬度、经度`。
- **路网**：运行 `python -m traffic_overwatch fetch-map` 从 OpenStreetMap 下载（约 59MB，只需一次）。

## 使用

```bash
# 1. 检测：用 11-16 ~ 11-27 作为历史，检测 11-28
python -m traffic_overwatch detect \
    --history data/flow/20111116.csv data/flow/20111117.csv ... \
    --target data/flow/20111128.csv

# 2. 评估：与当天真实事故对比
python -m traffic_overwatch fetch-map
python -m traffic_overwatch evaluate --accidents data/accidents/n_11.28.csv

# 3. 把事故点画到地图上
python -m traffic_overwatch map --accidents data/accidents/n_11.28.csv
```

输出在 `output/`：`scores.csv`（路段×时段得分矩阵）、`anomalies.csv`（异常列表）。
参数见 `python -m traffic_overwatch detect -h`。

## 项目结构

```
traffic_overwatch/
  data.py        读取流量 CSV、合并时间片
  scoring.py     NMF、聚类、邻居得分、历史得分
  pipeline.py    检测主流程
  evaluation.py  事故匹配与精确率/召回率
  cli.py         命令行入口
tests/           合成数据测试
```

## 与旧版的差异

重构时修掉了旧脚本中的几处问题，因此**结果不会与 2020 年的数字逐位一致**：

- 旧版历史得分里，第一天做了时段合并而其余天没有，列含义不一致；现在所有天统一处理。
- 旧版用 `os.listdir` 的顺序挑历史日期，顺序不确定；现在由 `--history` 显式指定。
- 旧版精确率按“事故×预测”配对计数，同一起事故可能被重复计入；现在每条异常、每起事故最多计一次。
- 旧版把得分写成 CSV 再读回，读回时表头和索引列造成时段错位 1；现在得分矩阵直接在内存中传递。
