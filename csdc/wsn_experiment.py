"""
WSN-DS 实验辅助函数模块。

独立模块以避免 Windows spawn multiprocessing 的 pickle 问题。
worker 自行构建 WSN_Network 实例，避免传输大型图对象。
"""

import random
from typing import Dict, Tuple

from .wsn_topology import WSN_Network
from .diagnosis_model import MMStarModel
from .algorithms import PMIFDMM_Star
from .evaluation import MetricsCalculator


# 缓存已构建的 network，避免重复创建
_network_cache = None


def _get_network():
    global _network_cache
    if _network_cache is None:
        _network_cache = WSN_Network()
    return _network_cache


def run_batch_wsn_mmstar(args) -> Tuple[int, int, Dict[str, float]]:
    """单进程内执行 runs 次 Monte Carlo 仿真（MM* + WSN-DS）。

    每个 worker 自行构建网络拓扑，避免 pickle 传输大型图对象。
    """
    num_faulty, m, runs, q, base_seed = args

    network = _get_network()
    all_nodes = network.nodes()
    rng = random.Random(base_seed)

    metrics_sum = dict.fromkeys(
        ["Accuracy", "Recall", "FNR", "G-mean", "F1-score"], 0.0
    )

    for i in range(runs):
        true_faulty = set(rng.sample(all_nodes, num_faulty))
        seed = base_seed + i * 10000
        model = MMStarModel(network, true_faulty, q=q, seed=seed)
        algo = PMIFDMM_Star(network, model, m)
        _, predicted_faulty = algo.run()
        result = MetricsCalculator.compute(
            predicted_faulty, true_faulty, set(all_nodes)
        )
        for k in metrics_sum:
            metrics_sum[k] += result[k]

    avg_metrics = {k: v / runs for k, v in metrics_sum.items()}
    return num_faulty, m, avg_metrics
