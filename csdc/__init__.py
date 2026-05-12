"""
CSDC 间歇性故障诊断实验框架。

复现论文: "Intermittent Fault Diagnosis of Data Center Network
CSDC Under Probabilistic Fault Model" (Lin et al., 2025).

模块:
  - topology:   网络拓扑 (CSDC_Network)
  - pmc_model:  PMC 故障测试模型 (PMCIntermittentModel)
  - algorithms: 核心诊断算法 (GWMTN, OBmWS, PMIFDPMC)
  - evaluation: 评估指标 (MetricsCalculator)
  - experiments: 实验运行器 (ExperimentRunner)
"""

from .topology import ABCNetwork, CSDC_Network
from .pmc_model import ABCTestModel, PMCIntermittentModel
from .algorithms import GWMTN, OBmWS, PMIFDPMC
from .evaluation import MetricsCalculator
from .experiments import ExperimentRunner

__all__ = [
    "ABCNetwork",
    "CSDC_Network",
    "ABCTestModel",
    "PMCIntermittentModel",
    "GWMTN",
    "OBmWS",
    "PMIFDPMC",
    "MetricsCalculator",
    "ExperimentRunner",
]
