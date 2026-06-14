"""
WSN-DS MM* 比较模型间歇性故障诊断实验 - 主入口。

复现论文 Section V-C 的 WSN-DS 实验:
  - 场景 A: 故障节点数 = 6
  - 场景 B: 故障节点数 ∈ {10, 30, 50, 60, 80, 100}

基于 MM* 比较模型，使用 PMIFDMM* 算法。
结果自动保存到 result/ 文件夹。
"""

import multiprocessing as mp
import os
import sys
import time
from typing import List

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from csdc.wsn_topology import WSN_Network  # 仅用于打印网络信息
from csdc.wsn_experiment import run_batch_wsn_mmstar


def run_experiment(
    num_faulty_list: List[int],
    m_list: List[int],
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
            (num_faulty, m, runs, q,
             seed_base + num_faulty * 1000 + m * 10)
            for num_faulty in num_faulty_list
        ]

        with mp.Pool(processes=n_jobs) as pool:
            results = pool.map(run_batch_wsn_mmstar, tasks)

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
    runs = 3    # 本地快速验证（单次 ~12s），论文使用 100,000
    q = 0.5
    output_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "result",
    )
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 70)
    print("  WSN-DS 间歇性故障诊断实验 - PMIFDMM* (MM* 模型)")
    print("  网络: 前 1000 节点 WSN-DS 随机拓扑")
    print(f"  Monte Carlo 次数: {runs}")
    print(f"  结果保存目录: {output_dir}")
    print("=" * 70)

    network = WSN_Network()
    print(f"\n网络信息: {network.num_nodes} 节点, {network.num_edges} 边")
    print(f"  Is_CH=0 组: {len(network.group0)} 节点 (50 边/节点)")
    print(f"  Is_CH=1 组: {len(network.group1)} 节点 (35 边/节点)")

    n_jobs = min(mp.cpu_count(), 4)
    print(f"并行进程数: {n_jobs}\n")

    t0 = time.time()

    # 场景 A: 6 故障节点, m ∈ {4, 8, 12, ..., 32}
    m_list = list(range(4, 33, 4))

    print(f"{'='*70}")
    print(f"  场景 A: 故障节点数 = 6, m ∈ {m_list}")
    print(f"{'='*70}\n")

    df_a = run_experiment([6], m_list, q, runs, n_jobs)
    print()
    print(format_table(df_a, "场景 A: 6 Intermittent Fault Nodes"))
    path_a = os.path.join(output_dir, "scenario_a_wsn_table.csv")
    df_a.to_csv(path_a, index=False, float_format="%.6f")
    print(f"  [结果已保存] {path_a}")

    # 场景 B: 10, 30, 50, 60, 80, 100 故障节点
    fault_counts = [10, 30, 50, 60, 80, 100]
    print(f"\n{'='*70}")
    print(f"  场景 B: 故障节点数 ∈ {fault_counts}, m ∈ {m_list}")
    print(f"{'='*70}\n")

    df_b = run_experiment(fault_counts, m_list, q, runs, n_jobs)
    print()
    print(format_table(df_b, "场景 B: 10~100 Intermittent Fault Nodes"))
    path_b = os.path.join(output_dir, "scenario_b_wsn_table.csv")
    df_b.to_csv(path_b, index=False, float_format="%.6f")
    print(f"  [结果已保存] {path_b}")

    # 保存汇总文件
    summary_path = os.path.join(output_dir, "summary_wsn.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("WSN-DS MM* (PMIFDMM*) 实验汇总\n")
        f.write(f"WSN 前1000节点随机拓扑, q={q}, runs={runs}\n\n")
        f.write(format_table(df_a, "场景 A: 6 Intermittent Fault Nodes"))
        f.write("\n\n")
        f.write(format_table(df_b, "场景 B: 10~100 Intermittent Fault Nodes"))
        f.write("\n")
    print(f"\n[汇总文件已保存] {summary_path}")

    elapsed = time.time() - t0
    print(f"\n实验完成。总耗时: {elapsed:.0f}s")
    return df_a, df_b


if __name__ == "__main__":
    main()
