# CSDC 数据中心网络间歇性故障诊断

复现论文 **"Intermittent Fault Diagnosis of Data Center Network CSDC Under Probabilistic Fault Model"** (Lin et al., IEEE TON 2025) 中提出的 PMIFDPMC 算法及实验框架。

## 项目简介

该项目实现了 PMC（Preparata/Metze/Chien）诊断模型下 CSDC 数据中心的**间歇性故障诊断算法**，支持蒙特卡洛仿真与多项评估指标，用于验证算法在不同故障规模下的诊断性能。

核心功能：
- 构建 n 维 CSDC 数据中心逻辑拓扑 C_n（2n-正则图）
- 模拟 PMC 模型下的间歇性故障节点测试行为（概率 q = 0.5）
- 实现 PMIFDPMC 诊断算法（含 GWMTN 加权测试网络生成 + OBmWS 双向 m-权重子图分析）
- 蒙特卡洛仿真评估 Accuracy / Recall / FNR / G-mean / F1-score 五项指标
- 多进程并行加速，支持大规模实验

## 核心技术栈

| 类别 | 技术 |
|------|------|
| 语言 | Python 3.8+ |
| 图论 | NetworkX |
| 数据处理 | Pandas |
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

### 4. 运行测试

```bash
python -m pytest tests/
```

## 项目目录结构

```
network-fault-diagnosis/
├── csdc/                     # 核心包
│   ├── __init__.py           # 包入口，导出所有公开接口
│   ├── topology.py           # 网络拓扑（CSDC_Network, C_n逻辑结构）
│   ├── pmc_model.py          # PMC 间歇性故障测试模型
│   ├── algorithms.py         # 核心诊断算法（GWMTN, OBmWS, PMIFDPMC）
│   ├── evaluation.py         # 评估指标（Accuracy, Recall, FNR, G-mean, F1）
│   ├── experiments.py        # 实验运行器（场景 A / 场景 B，多进程并行）
│   ├── main.py               # 主入口，运行完整实验并保存结果
│   ├── tuopu.txt             # 拓扑结构说明文档
│   └── *.pdf                 # 参考论文
├── tests/                    # 单元测试
│   ├── __init__.py
│   └── test_topology.py      # 拓扑构造正确性测试
├── result/                   # 实验结果输出
│   ├── scenario_a_table_II.csv   # 场景 A（故障节点数=6）
│   ├── scenario_b_table_III.csv  # 场景 B（故障节点数 7~10）
│   └── summary.txt               # 实验汇总报告
└── .gitignore
```

### 模块说明

| 模块 | 功能 |
|------|------|
| `topology.py` | 构建 n 维 CSDC 拓扑 C_n，节点数 N = n × 2^n，每节点度数 2n |
| `pmc_model.py` | PMC 测试模型：正常→正常=0，正常→故障=1，故障作为测试者随机输出；间歇性节点概率 q 处于故障态 |
| `algorithms.py` | PMIFDPMC：先通过 GWMTN 生成加权多重测试网络，再经 OBmWS 提取双向权重子图连通分支，最终分类故障/正常节点 |
| `evaluation.py` | 计算 Accuracy、Recall、FNR、G-mean、F1-score |
| `experiments.py` | 场景 A（Table II）和场景 B（Table III）的自动化实验运行器，支持多进程并行蒙特卡洛仿真 |

## 实验参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| n | 7 | CSDC 维度 |
| q | 0.5 | 间歇性故障概率 |
| runs | 100（论文 100,000） | 蒙特卡洛仿真次数 |
| n_jobs | CPU 核心数 | 并行进程数 |
