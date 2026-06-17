"""
BCube 网络 MM* 比较模型实验辅助模块。

基于 MM* 比较模型，使用 PMIFDMM* 算法在 BCube 网络上进行间歇性故障诊断实验。
worker 自行构建 BCube_Network 实例，避免传输大型图对象。
"""

import random
from typing import Dict, Tuple

from .topology import BCube_Network
from .diagnosis_model import MMStarModel
from .algorithms import PMIFDMM_Star
from .evaluation import MetricsCalculator


# 缓存已构建的 network，避免重复创建
_network_cache = None


def _get_network(n: int, k: int):
    global _network_cache
    if _network_cache is None:
        _network_cache = BCube_Network(n, k)
    return _network_cache


def run_batch_bcube_mmstar(args) -> Tuple[int, int, Dict[str, float]]:
    """单进程内执行 runs 次 Monte Carlo 仿真（MM* + BCube）。

    每个 worker 自行构建网络拓扑，避免 pickle 传输大型图对象。
    """
    num_faulty, m, runs, n, k, q, base_seed = args

    network = BCube_Network(n, k)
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
