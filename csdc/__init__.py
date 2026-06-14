"""
BDCN 网络间歇性故障诊断实验框架。

基于论文 "基于比较和概率故障模型下的BDCN网络间歇性故障诊断算法" (Li et al.)，
实现 MM* 比较模型下的 PMIFDMM* 诊断算法。

模块:
  - topology:   网络拓扑 (CSDC_Network, BCube_Network, RRect_Network)
  - pmc_model:  PMC 模型 + MM* 比较模型 (PMCIntermittentModel, MMStarModel)
  - algorithms: 诊断算法 (PMC 系列 + MM* 系列)
  - evaluation: 评估指标 (MetricsCalculator)
  - experiments: 实验运行器 (ExperimentRunner, MMStarExperimentRunner)
"""

from .topology import ABCNetwork, BCube_Network, CSDC_Network, RRect_Network
from .diagnosis_model import ABCTestModel, ABCComparisonModel, MMStarModel, PMCIntermittentModel
from .algorithms import GWMTN, GWMCN, OBmWS, OBmWSWMCN, PMIFDMM_Star, PMIFDPMC
from .evaluation import MetricsCalculator
from .experiments import ExperimentRunner, MMStarExperimentRunner

__all__ = [
    "ABCNetwork",
    "BCube_Network",
    "CSDC_Network",
    "RRect_Network",
    "ABCTestModel",
    "ABCComparisonModel",
    "MMStarModel",
    "PMCIntermittentModel",
    "GWMTN",
    "GWMCN",
    "OBmWS",
    "OBmWSWMCN",
    "PMIFDMM_Star",
    "PMIFDPMC",
    "MetricsCalculator",
    "ExperimentRunner",
    "MMStarExperimentRunner",
]
