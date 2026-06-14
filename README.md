# BDCN 数据中心网络间歇性故障诊断

复现 **"基于比较和概率故障模型下的BDCN网络间歇性故障诊断算法"** (Li et al.)，实现 PMC 和 MM* 比较模型下的间歇性故障诊断算法及实验框架。

- [项目简介](#项目简介)
- [核心技术栈](#核心技术栈)
- [本地运行步骤](#本地运行步骤)
- [项目目录结构](#项目目录结构)
- [实验参数](#实验参数)

## 项目简介

该项目实现了 BDCN 数据中心网络（CSDC / BCube / RRect）在 PMC 和 MM* 两种诊断模型下的间歇性故障诊断算法，支持蒙特卡洛仿真与多项评估指标，用于验证算法在不同故障规模下的诊断性能。

- **PMC 模型**: 实现 PMIFDPMC 算法（GWMTN + OBmWS）
- **MM\* 比较模型**: 实现 PMIFDMM\* 算法（GWMCN + OBmWSWMCN）

## 核心技术栈

| 类别 | 技术 |
|------|------|
| 语言 | Python 3.8+ |
| 图论 | networkx |
| 数据处理 | pandas |
| 并行计算 | multiprocessing |

## 本地运行步骤

### 1. 克隆仓库

```bash
git clone https://github.com/zhangyugege0412/network-fault-diagnosis.git
cd network-fault-diagnosis
```

### 2. 创建虚拟环境并安装依赖

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate

pip install networkx pandas
```

### 3. 运行实验

```bash
python csdc/main.py
```

## 项目目录结构

```
network-fault-diagnosis/
├── csdc/                        # 核心包
│   ├── __init__.py              # 包入口
│   ├── topology.py              # 网络拓扑 (CSDC / BCube / RRect)
│   ├── diagnosis_model.py       # 诊断模型 (PMC 间歇性 + MM* 比较)
│   ├── algorithms.py            # 诊断算法 (PMC: GWMTN/OBmWS/PMIFDPMC, MM*: GWMCN/OBmWSWMCN/PMIFDMM*)
│   ├── evaluation.py            # 评估指标 (Accuracy / Recall / FNR / G-mean / F1)
│   ├── experiments.py           # 实验运行器 (PMC + MM* 场景 A/B，多进程并行)
│   ├── main.py                  # 主入口 (BCube MM* 实验)
│   ├── bdcn.txt                 # BDCN 网络参考数据
│   ├── bcube_rrect.txt          # BCube/RRect 参考数据
│   └── *.pdf                    # 参考论文
├── result/                      # 实验结果输出 (CSV + 汇总报告)
│   ├── scenario_a_table_II.csv
│   ├── scenario_b_table_III.csv
│   └── summary.txt
└── .gitignore
```

## 实验参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| n | 4 | BCube 交换机端口数 |
| k | 4 | BCube 维度 (节点数 = n^(k+1)) |
| q | 0.5 | 间歇性故障概率 |
| runs | 100 | 蒙特卡洛仿真次数（论文原始为 100,000） |
| n_jobs | CPU 核心数 | 并行进程数 |
