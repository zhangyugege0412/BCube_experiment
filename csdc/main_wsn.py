"""
BCube 网络 MM* 比较模型间歇性故障诊断实验 - 主入口。

基于 MM* 比较模型，使用 PMIFDMM* 算法在 BCube 网络上进行实验。
严格遵循论文实验设计范式:
  - 场景 A (Table II):  故障节点数 = t (诊断度以内), m ∈ {2,4,...,24}
  - 场景 B (Table III): 故障节点数 ∈ {t+1, t+2, t+3, t+4} (刚超诊断度), m ∈ {2,4,...,22}
  - 场景 B (Table IV):  故障节点数 ∈ {40,60,80,100} (远超诊断度), m ∈ {4,8,...,32}

BCube(n,k) 诊断度 t = δ-1 = (k+1)(n-1)-1
结果自动保存到 result/ 文件夹。
"""

import multiprocessing as mp
import os
import sys
import time
from typing import List

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from csdc.topology import BCube_Network
from csdc.wsn_experiment import run_batch_bcube_mmstar
from csdc.plotting import plot_figure_10


def run_experiment(
    num_faulty_list: List[int],
    m_list: List[int],
    n: int,
    k: int,
    q: float,
    runs: int,
    n_jobs: int = None,
) -> pd.DataFrame:
    """执行一组实验场景，返回结构化 DataFrame。"""
    if n_jobs is None:
        n_jobs = mp.cpu_count()

    seed_base = 42
    all_rows = []
    total_m = len(m_list) * len(num_faulty_list)

    for m in m_list:
        tasks = [
            (num_faulty, m, runs, n, k, q,
             seed_base + num_faulty * 1000 + m * 10)
            for num_faulty in num_faulty_list
        ]

        with mp.Pool(processes=n_jobs) as pool:
            results = pool.map(run_batch_bcube_mmstar, tasks)

        for num_faulty, m_val, metrics in results:
            row = {"Faulty Nodes": num_faulty, "m (Tests)": m_val}
            row.update(metrics)
            all_rows.append(row)

        done = len(all_rows)
        print(f"  [进度] m={m:>3} 完成 ({done}/{total_m})")

    df = pd.DataFrame(all_rows)
    return df.sort_values(["Faulty Nodes", "m (Tests)"]).reset_index(drop=True)


def format_table(df: pd.DataFrame, title: str) -> str:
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
            f"{row['Accuracy']:>9.4%}  {row['Recall']:>8.2%}  "
            f"{row['FNR']:>7.2%}  {row['G-mean']:>7.2%}  "
            f"{row['F1-score']:>8.2%}"
        )
        lines.append(line)
    lines.append(f"{'─'*80}")
    return "\n".join(lines)


def main():
    runs = 100        # 本地快速验证，论文使用 100,000
    q = 0.5
    n = 4           # BCube 端口因子
    k = 4           # BCube 维度 → n^{k+1} = 1024 节点
    degree = (k + 1) * (n - 1)  # = 15
    diagnosability = degree - 1  # t = 14

    output_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "result",
    )
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 70)
    print("  BCube 网络间歇性故障诊断实验 - PMIFDMM* (MM* 模型)")
    print(f"  网络: BCube({n},{k}), 节点数={n**(k+1)}, 度数={degree}")
    print(f"  诊断度 t = {diagnosability}")
    print(f"  Monte Carlo 次数: {runs}")
    print(f"  结果保存目录: {output_dir}")
    print("=" * 70)

    network = BCube_Network(n, k)
    print(f"\n网络信息: {network.num_nodes} 节点, {network.num_edges} 边")
    print(f"  正则图度数: {degree}")

    n_jobs = min(mp.cpu_count(), 4)
    print(f"并行进程数: {n_jobs}\n")

    t0 = time.time()

    # ============================================================
    # 场景 A (Table II): 故障数 = 诊断度 t, m ∈ {2,4,...,24}
    # ============================================================
    m_list_a = list(range(2, 25, 2))
    fault_count_a = diagnosability  # = 14

    print(f"{'='*70}")
    print(f"  场景 A (Table II): 故障节点数 = {fault_count_a} (= t), m ∈ {m_list_a}")
    print(f"{'='*70}\n")

    df_a = run_experiment([fault_count_a], m_list_a, n, k, q, runs, n_jobs)
    print()
    title_a = f"Table II: {fault_count_a} Intermittent Fault Nodes (= t)"
    print(format_table(df_a, title_a))
    path_a = os.path.join(output_dir, "scenario_a_table_II_BCube.csv")
    df_a.to_csv(path_a, index=False, float_format="%.6f")
    print(f"  [结果已保存] {path_a}")

    # ============================================================
    # 场景 B Part 1 (Table III): 故障数刚超诊断度, m ∈ {2,4,...,22}
    # ============================================================
    m_list_b1 = list(range(2, 23, 2))
    fault_counts_b1 = [diagnosability + i for i in range(1, 5)]  # {15,16,17,18}

    print(f"\n{'='*70}")
    print(f"  场景 B (Table III): 故障节点数 ∈ {fault_counts_b1}, m ∈ {m_list_b1}")
    print(f"{'='*70}\n")

    df_b1 = run_experiment(fault_counts_b1, m_list_b1, n, k, q, runs, n_jobs)
    print()
    title_b1 = f"Table III: {fault_counts_b1[0]}~{fault_counts_b1[-1]} Intermittent Fault Nodes"
    print(format_table(df_b1, title_b1))
    path_b1 = os.path.join(output_dir, "scenario_b_table_III_BCube.csv")
    df_b1.to_csv(path_b1, index=False, float_format="%.6f")
    print(f"  [结果已保存] {path_b1}")

    # ============================================================
    # 场景 B Part 2 (Table IV): 故障数远超诊断度, m ∈ {4,8,...,32}
    # ============================================================
    m_list_b2 = list(range(4, 33, 4))
    fault_counts_b2 = [40, 60, 80, 100]

    print(f"\n{'='*70}")
    print(f"  场景 B (Table IV): 故障节点数 ∈ {fault_counts_b2}, m ∈ {m_list_b2}")
    print(f"{'='*70}\n")

    df_b2 = run_experiment(fault_counts_b2, m_list_b2, n, k, q, runs, n_jobs)
    print()
    title_b2 = f"Table IV: {fault_counts_b2[0]}~{fault_counts_b2[-1]} Intermittent Fault Nodes"
    print(format_table(df_b2, title_b2))
    path_b2 = os.path.join(output_dir, "scenario_b_table_IV_BCube.csv")
    df_b2.to_csv(path_b2, index=False, float_format="%.6f")
    print(f"  [结果已保存] {path_b2}")

    # 保存汇总文件
    summary_path = os.path.join(output_dir, "summary_BCube.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"BCube({n},{k}) MM* (PMIFDMM*) 实验汇总\n")
        f.write(f"节点数={n**(k+1)}, 度数={degree}, 诊断度t={diagnosability}, q={q}, runs={runs}\n\n")
        f.write(format_table(df_a, title_a))
        f.write("\n\n")
        f.write(format_table(df_b1, title_b1))
        f.write("\n\n")
        f.write(format_table(df_b2, title_b2))
        f.write("\n")
    print(f"\n[汇总文件已保存] {summary_path}")

    # 绘制 Fig. 10 风格的多子图对比图
    print(f"\n{'='*70}")
    print(f"  绘制实验结果图表 (2×4 子图)")
    print(f"{'='*70}")
    fig_path = os.path.join(output_dir, "figure_10_metrics.png")
    plot_figure_10(
        df_b1, df_b2,
        fault_counts_row1=fault_counts_b1,   # {15, 16, 17, 18}
        fault_counts_row2=fault_counts_b2,   # {40, 60, 80, 100}
        output_path=fig_path,
        x_max_row1=25,
        x_max_row2=35,
    )

    elapsed = time.time() - t0
    print(f"\n实验完成。总耗时: {elapsed:.0f}s")
    return df_a, df_b1, df_b2


if __name__ == "__main__":
    main()
