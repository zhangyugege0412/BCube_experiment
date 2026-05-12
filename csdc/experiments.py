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
from functools import partial
from typing import Dict, List, Optional, Tuple

import pandas as pd

from .topology import ABCNetwork, CSDC_Network
from .pmc_model import PMCIntermittentModel
from .algorithms import PMIFDPMC
from .evaluation import MetricsCalculator


def _single_run(
    network: ABCNetwork,
    true_faulty: set,
    m: int,
    q: float,
    seed: int,
) -> Dict[str, float]:
    """执行单次诊断并返回指标。"""
    model = PMCIntermittentModel(network, true_faulty, q=q, seed=seed)
    algo = PMIFDPMC(network, model, m)
    fault_free, predicted_faulty = algo.run()
    return MetricsCalculator.compute(
        predicted_faulty, true_faulty, set(network.nodes())
    )


def _run_batch(args) -> Tuple[int, int, Dict[str, float]]:
    """
    单进程内执行 runs 次 Monte Carlo 仿真。

    Args:
        args: (num_faulty, m, runs, n, q, base_seed)

    Returns:
        (num_faulty, m, averaged_metrics_dict)
    """
    num_faulty, m, runs, n, q, base_seed = args
    network = CSDC_Network(n)
    all_nodes = network.nodes()
    rng = random.Random(base_seed)

    metrics_sum = {"Accuracy": 0.0, "Recall": 0.0, "FNR": 0.0,
                   "G-mean": 0.0, "F1-score": 0.0}

    for i in range(runs):
        # 随机选择 num_faulty 个故障节点
        true_faulty = set(rng.sample(all_nodes, num_faulty))
        seed = base_seed + i * 10000
        result = _single_run(network, true_faulty, m, q, seed)
        for k in metrics_sum:
            metrics_sum[k] += result[k]

    # 平均
    avg_metrics = {k: v / runs for k, v in metrics_sum.items()}
    return num_faulty, m, avg_metrics


class ExperimentRunner:
    """
    自动化实验运行器。

    支持场景 A (Table II) 和场景 B (Table III)，
    输出结构化数据表格。
    """

    METRIC_NAMES = ["Accuracy", "Recall", "FNR", "G-mean", "F1-score"]

    def __init__(
        self,
        n: int = 7,
        q: float = 0.5,
        runs: int = 100,
        n_jobs: int = None,
    ):
        """
        Args:
            n: CSDC 维度
            q: 间歇故障概率
            runs: 每组参数的 Monte Carlo 仿真次数 (默认 100)
            n_jobs: 并行进程数 (默认 CPU 核心数)
        """
        self.n = n
        self.q = q
        self.runs = runs
        self.n_jobs = n_jobs or mp.cpu_count()

    # ---- 场景定义 ----

    @staticmethod
    def scenario_a_m_values() -> List[int]:
        """场景 A: m ∈ [2, 4, 6, ..., 24]"""
        return list(range(2, 25, 2))

    @staticmethod
    def scenario_b_m_values() -> List[int]:
        """场景 B: m ∈ [2, 4, 6, ..., 22]"""
        return list(range(2, 23, 2))

    @staticmethod
    def scenario_b_faulty_counts() -> List[int]:
        """场景 B: 故障节点数 ∈ {7, 8, 9, 10}"""
        return [7, 8, 9, 10]

    # ---- 实验执行 ----

    def run_scenario(self, num_faulty_list: List[int], m_list: List[int]) -> pd.DataFrame:
        """
        执行一组实验场景，返回结构化 DataFrame。

        按 m 值逐个处理，每个 m 完成后立即显示进度。
        """
        seed_base = 42
        all_rows = []
        total_m = len(m_list) * len(num_faulty_list)

        for m in m_list:
            tasks = []
            for num_faulty in num_faulty_list:
                tasks.append((num_faulty, m, self.runs, self.n, self.q,
                              seed_base + num_faulty * 1000 + m * 10))

            with mp.Pool(processes=self.n_jobs) as pool:
                results = pool.map(_run_batch, tasks)

            for num_faulty, m_val, metrics in results:
                row = {"Faulty Nodes": num_faulty, "m (Tests)": m_val}
                row.update(metrics)
                all_rows.append(row)

            # 每个 m 完成立即显示
            done = len(all_rows)
            last = results[-1] if results else (0, m, {})
            recall = last[2].get("Recall", 0) if len(num_faulty_list) == 1 else None
            if recall is not None:
                print(f"  [进度] m={m:>3} 完成 ({done}/{total_m}), Recall={recall:.2%}")
            else:
                print(f"  [进度] m={m:>3} 完成 ({done}/{total_m})")

        df = pd.DataFrame(all_rows)
        return df.sort_values(["Faulty Nodes", "m (Tests)"]).reset_index(drop=True)

    def run_scenario_a(self, output_dir: Optional[str] = None) -> pd.DataFrame:
        """场景 A: 6 个故障节点。"""
        print(f"\n{'='*70}")
        print(f"  场景 A (Table II): 故障节点数 = 6, n = {self.n}")
        print(f"  测试迭代 m ∈ {self.scenario_a_m_values()}")
        print(f"  Monte Carlo 次数: {self.runs}, 并行进程: {self.n_jobs}")
        print(f"{'='*70}\n")

        df = self.run_scenario([6], self.scenario_a_m_values())
        self._print_table(df, "Table II: 6 Intermittent Fault Nodes")
        if output_dir:
            path = os.path.join(output_dir, "scenario_a_table_II.csv")
            df.to_csv(path, index=False, float_format="%.6f")
            print(f"  [结果已保存] {path}")
        return df

    def run_scenario_b(self, output_dir: Optional[str] = None) -> pd.DataFrame:
        """场景 B: 7, 8, 9, 10 个故障节点。"""
        print(f"\n{'='*70}")
        print(f"  场景 B (Table III): 故障节点数 ∈ {self.scenario_b_faulty_counts()}")
        print(f"  测试迭代 m ∈ {self.scenario_b_m_values()}")
        print(f"  Monte Carlo 次数: {self.runs}, 并行进程: {self.n_jobs}")
        print(f"{'='*70}\n")

        df = self.run_scenario(self.scenario_b_faulty_counts(), self.scenario_b_m_values())
        self._print_table(df, "Table III: 7~10 Intermittent Fault Nodes")
        if output_dir:
            path = os.path.join(output_dir, "scenario_b_table_III.csv")
            df.to_csv(path, index=False, float_format="%.6f")
            print(f"  [结果已保存] {path}")
        return df

    # ---- 输出格式化 ----

    @staticmethod
    def _format_table_text(df: pd.DataFrame, title: str) -> str:
        """生成格式化的表格文本（用于文件保存）。"""
        lines = []
        lines.append(f"{'─'*80}")
        lines.append(f"  {title}")
        lines.append(f"{'─'*80}")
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
        """打印格式化的数据表格。"""
        print(self._format_table_text(df, title))
        print()
