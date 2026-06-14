"""
CSDC 间歇性故障诊断实验框架 - 主入口。

运行论文中的两组核心实验:
  - 场景 A (Table II): 故障节点数 = 6
  - 场景 B (Table III): 故障节点数 ∈ {7, 8, 9, 10}

结果自动保存到 result/ 文件夹。
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from csdc.experiments import ExperimentRunner


def main():
    runs = 100  # 本地快速验证，论文使用 100,000
    output_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "result",
    )
    os.makedirs(output_dir, exist_ok=True)

    runner = ExperimentRunner(n=7, q=0.5, runs=runs)

    print("=" * 70)
    print("  CSDC 间歇性故障诊断实验 - PMIFDPMC 算法复现")
    print("  论文: Intermittent Fault Diagnosis of Data Center Network")
    print("        CSDC Under Probabilistic Fault Model (Lin et al., 2025)")
    print(f"  Monte Carlo 次数: {runs}")
    print(f"  结果保存目录: {output_dir}")
    print("=" * 70)

    # 场景 A: Table II
    df_a = runner.run_scenario_a(output_dir=output_dir)

    # 场景 B: Table III
    df_b = runner.run_scenario_b(output_dir=output_dir)

    # 保存汇总文件
    summary_path = os.path.join(output_dir, "summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("CSDC PMIFDPMC 实验汇总\n")
        f.write(f"维度 n=7, q=0.5, runs={runs}\n\n")
        f.write(ExperimentRunner._format_table_text(df_a, "Table II: 6 Intermittent Fault Nodes"))
        f.write("\n\n")
        f.write(ExperimentRunner._format_table_text(df_b, "Table III: 7~10 Intermittent Fault Nodes"))
        f.write("\n")
    print(f"\n[汇总文件已保存] {summary_path}")

    print("\n实验完成。")

    return df_a, df_b


if __name__ == "__main__":
    main()
