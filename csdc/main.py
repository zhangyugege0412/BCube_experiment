"""
RRect 网络 MM* 比较模型间歇性故障诊断实验框架 - 主入口。

运行论文中的两组核心实验:
  - 场景 A (Table II): 故障节点数 = 6
  - 场景 B (Table III): 故障节点数 ∈ {7, 8, 9, 10}

基于 MM* 比较模型，使用 PMIFDMM* 算法。
结果自动保存到 result/ 文件夹。
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) # 为了找到csdc文件夹

from csdc.experiments import MMStarExperimentRunner


def main():
    runs = 100  # 本地快速验证，论文使用 100,000
    output_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "result",
    )
    os.makedirs(output_dir, exist_ok=True) # 创建定义好的result文件夹

    runner = MMStarExperimentRunner(n=2, rr_m=5, k=2, q=0.5, runs=runs, network_label="RRect")

    print("=" * 70)
    print("  RRect 间歇性故障诊断实验 - PMIFDMM* (MM* 模型)")
    print("  网络: RRect(2,5,2) — 40 节点, 19-正则图")
    print(f"  Monte Carlo 次数: {runs}")
    print(f"  结果保存目录: {output_dir}")
    print("=" * 70)

    # 场景 A: Table II
    df_a = runner.run_scenario_a(output_dir=output_dir)

    # 场景 B: Table III
    df_b = runner.run_scenario_b(output_dir=output_dir)

    # 保存汇总文件
    summary_path = os.path.join(output_dir, f"summary_{runner.network_label}.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"RRect MM* (PMIFDMM*) 实验汇总\n")
        f.write(f"RRect({runner.n},{runner.rr_m},{runner.k}), q=0.5, runs={runs}\n\n")
        f.write(MMStarExperimentRunner._format_table_text(df_a, "Table II: 6 Intermittent Fault Nodes"))
        f.write("\n\n")
        f.write(MMStarExperimentRunner._format_table_text(df_b, "Table III: 7~10 Intermittent Fault Nodes"))
        f.write("\n")
    print(f"\n[汇总文件已保存] {summary_path}")

    print("\n实验完成。")

    return df_a, df_b


if __name__ == "__main__":
    main()
