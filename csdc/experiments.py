"""
实验与评估模块。

实现论文中的两组实验场景:
  - 场景 A (Table II): 故障节点数 = 6, m ∈ [2,4,...,24]
  - 场景 B (Table III): 故障节点数 ∈ {7,8,9,10}, m ∈ [2,4,...,22]

使用 multiprocessing 实现多进程并行加速蒙特卡洛模拟。
"""

import multiprocessing as mp
import os
import random
from typing import Dict, List, Optional, Tuple

import pandas as pd

from .topology import ABCNetwork, RRect_Network
from .diagnosis_model import PMCIntermittentModel, MMStarModel
from .algorithms import PMIFDPMC, PMIFDMM_Star
from .evaluation import MetricsCalculator


def _run_batch_pmc(args) -> Tuple[int, int, Dict[str, float]]:
    """单进程内执行 runs 次 Monte Carlo 仿真（PMC 模型）。"""
    num_faulty, m, runs, n, rr_m, k, q, base_seed = args
    network = RRect_Network(n, rr_m, k)
    all_nodes = network.nodes()
    rng = random.Random(base_seed)

    metrics_sum = dict.fromkeys(
        ["Accuracy", "Recall", "FNR", "G-mean", "F1-score"], 0.0
    )

    for i in range(runs):
        true_faulty = set(rng.sample(all_nodes, num_faulty))
        seed = base_seed + i * 10000
        model = PMCIntermittentModel(network, true_faulty, q=q, seed=seed)
        algo = PMIFDPMC(network, model, m)
        fault_free, predicted_faulty = algo.run()
        result = MetricsCalculator.compute(
            predicted_faulty, true_faulty, set(all_nodes)
        )
        for k in metrics_sum:
            metrics_sum[k] += result[k]

    avg_metrics = {k: v / runs for k, v in metrics_sum.items()}
    return num_faulty, m, avg_metrics


def _run_batch_mmstar(args) -> Tuple[int, int, Dict[str, float]]:
    """单进程内执行 runs 次 Monte Carlo 仿真（MM* 模型）。"""
    num_faulty, m, runs, n, rr_m, k, q, base_seed = args
    network = RRect_Network(n, rr_m, k)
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
        fault_free, predicted_faulty = algo.run()
        result = MetricsCalculator.compute(
            predicted_faulty, true_faulty, set(all_nodes)
        )
        for k in metrics_sum:
            metrics_sum[k] += result[k]

    avg_metrics = {k: v / runs for k, v in metrics_sum.items()}
    return num_faulty, m, avg_metrics


class ExperimentRunner:
    """自动化实验运行器，支持场景 A/B 和结构化数据输出。"""

    METRIC_NAMES = ["Accuracy", "Recall", "FNR", "G-mean", "F1-score"]
    _batch_fn = staticmethod(_run_batch_pmc)

    def __init__(
        self,
        n: int = 2,
        rr_m: int = 5,
        k: int = 2,
        q: float = 0.5,
        runs: int = 100,
        n_jobs: int = None,
        network_label: str = "RRect",
    ):
        self.n = n
        self.rr_m = rr_m
        self.k = k
        self.q = q
        self.runs = runs
        self.n_jobs = n_jobs or mp.cpu_count()
        self.network_label = network_label

    @staticmethod
    def scenario_a_m_values() -> List[int]:
        return list(range(2, 25, 2))

    @staticmethod
    def scenario_b_m_values() -> List[int]:
        return list(range(2, 23, 2))

    @staticmethod
    def scenario_b_faulty_counts() -> List[int]:
        return [7, 8, 9, 10]

    def run_scenario(self, num_faulty_list: List[int], m_list: List[int]) -> pd.DataFrame:
        """执行一组实验场景，返回结构化 DataFrame。"""
        seed_base = 42
        all_rows = []
        total_m = len(m_list) * len(num_faulty_list)

        for m in m_list:
            tasks = [
                (num_faulty, m, self.runs, self.n, self.rr_m, self.k, self.q,
                 seed_base + num_faulty * 1000 + m * 10)
                for num_faulty in num_faulty_list
            ]

            with mp.Pool(processes=self.n_jobs) as pool:
                results = pool.map(self._batch_fn, tasks)

            for num_faulty, m_val, metrics in results:
                row = {"Faulty Nodes": num_faulty, "m (Tests)": m_val}
                row.update(metrics)
                all_rows.append(row)

            done = len(all_rows)
            print(f"  [进度] m={m:>3} 完成 ({done}/{total_m})")

        df = pd.DataFrame(all_rows)
        return df.sort_values(["Faulty Nodes", "m (Tests)"]).reset_index(drop=True)

    def run_scenario_a(self, output_dir: Optional[str] = None) -> pd.DataFrame:
        print(f"\n{'='*70}")
        print(f"  场景 A (Table II): 故障节点数 = 6, RRect({self.n},{self.rr_m},{self.k})")
        print(f"  网络规模: {(self.n ** self.k) * self.n * self.rr_m} 节点")
        print(f"  测试迭代 m ∈ {self.scenario_a_m_values()}")
        print(f"  Monte Carlo 次数: {self.runs}, 并行进程: {self.n_jobs}")
        print(f"{'='*70}\n")

        df = self.run_scenario([6], self.scenario_a_m_values())
        self._print_table(df, "Table II: 6 Intermittent Fault Nodes")
        if output_dir:
            path = os.path.join(output_dir, f"scenario_a_table_II_{self.network_label}.csv")
            df.to_csv(path, index=False, float_format="%.6f")
            print(f"  [结果已保存] {path}")
        return df

    def run_scenario_b(self, output_dir: Optional[str] = None) -> pd.DataFrame:
        print(f"\n{'='*70}")
        print(f"  场景 B (Table III): 故障节点数 ∈ {self.scenario_b_faulty_counts()}")
        print(f"  网络规模: {(self.n ** self.k) * self.n * self.rr_m} 节点")
        print(f"  测试迭代 m ∈ {self.scenario_b_m_values()}")
        print(f"  Monte Carlo 次数: {self.runs}, 并行进程: {self.n_jobs}")
        print(f"{'='*70}\n")

        df = self.run_scenario(self.scenario_b_faulty_counts(), self.scenario_b_m_values())
        self._print_table(df, "Table III: 7~10 Intermittent Fault Nodes")
        if output_dir:
            path = os.path.join(output_dir, f"scenario_b_table_III_{self.network_label}.csv")
            df.to_csv(path, index=False, float_format="%.6f")
            print(f"  [结果已保存] {path}")
        return df

    @staticmethod
    def _format_table_text(df: pd.DataFrame, title: str) -> str:
        lines = [f"{'─'*80}", f"  {title}", f"{'─'*80}"]
        header = (
            f"{'Faults':>7}  {'m':>4}  "
            f"{'Accuracy':>10}  {'Recall':>9}  {'FNR':>8}  "
            f"{'G-mean':>8}  {'F1-score':>9}"
        )
        lines.append(header)
        lines.append(f"{'─'*80}")
        for _, row in df.iterrows():
            line = (
                f"{int(row['Faulty Nodes']):>7}  {int(row['m (Tests)']):>4}  "
                f"{row['Accuracy']:>9.4%}  {row['Recall']:>8.2%}  {row['FNR']:>7.2%}  "
                f"{row['G-mean']:>7.2%}  {row['F1-score']:>8.2%}"
            )
            lines.append(line)
        lines.append(f"{'─'*80}")
        return "\n".join(lines)

    def _print_table(self, df: pd.DataFrame, title: str):
        print(self._format_table_text(df, title))
        print()


class MMStarExperimentRunner(ExperimentRunner):
    """MM* 比较模型实验运行器，使用 MMStarModel + PMIFDMM_Star。"""

    _batch_fn = staticmethod(_run_batch_mmstar)
