"""
实验图表绘制模块。

生成论文风格的 2×4 多子图折线图，展示不同故障节点数下
各评估指标随测试轮数 m 的变化趋势。

对应论文 Fig. 10 的图表格式。
"""

import os
from typing import List, Optional

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 字体设置
matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans", "Microsoft YaHei", "SimHei"]
matplotlib.rcParams["axes.unicode_minus"] = False

# 指标线型配置
METRIC_STYLES = {
    "Accuracy": {"color": "blue", "linestyle": "--", "marker": "o", "label": "Accuracy"},
    "Recall":   {"color": "red", "linestyle": "-.", "marker": "*", "label": "Recall"},
    "FNR":      {"color": "green", "linestyle": "-", "marker": "v", "label": "FNR"},
    "F1-score": {"color": "purple", "linestyle": ":", "marker": "s", "label": "F1"},
    "G-mean":   {"color": "deepskyblue", "linestyle": "-", "marker": "", "label": "G-mean"},
}

ROW1_LABELS = ["(a)", "(b)", "(c)", "(d)"]
ROW2_LABELS = ["(e)", "(f)", "(g)", "(h)"]


def _filter_data(df: pd.DataFrame, fault_count: int) -> pd.DataFrame:
    return df[df["Faulty Nodes"] == fault_count].sort_values("m (Tests)")


def _draw_one_subplot(ax, df: pd.DataFrame, fault_count: int, subtitle: str,
                      x_max: Optional[int] = None, is_bottom: bool = False,
                      is_left: bool = False):
    """在给定 axes 上绘制单个子图的 5 条指标折线。"""
    data = _filter_data(df, fault_count)
    if data.empty:
        ax.text(0.5, 0.5, "No Data", transform=ax.transAxes,
                ha="center", va="center", fontsize=10)
        ax.set_title(subtitle, fontsize=10, fontweight="bold", pad=4)
        return

    x = data["m (Tests)"].values

    for metric, style in METRIC_STYLES.items():
        y = data[metric].values
        kw = {
            "color": style["color"],
            "linestyle": style["linestyle"],
            "linewidth": 1.2,
            "markersize": 4 if style["marker"] else 0,
        }
        if style["marker"]:
            kw["marker"] = style["marker"]
        ax.plot(x, y, **kw)

    ax.set_ylim(0, 1.05)
    ax.set_yticks(np.arange(0, 1.1, 0.2))
    if x_max:
        ax.set_xlim(0, x_max)
    ax.tick_params(labelsize=7)

    if is_bottom:
        ax.set_xlabel("Number of tests", fontsize=8, fontfamily="DejaVu Sans")
    if is_left:
        ax.set_ylabel("Value of metrics", fontsize=8, fontfamily="DejaVu Sans")

    ax.grid(True, linestyle=":", alpha=0.5)

    # 标题放在子图上方
    ax.set_title(subtitle, fontsize=10, fontweight="bold", pad=4)


def plot_figure_10(df_row1: pd.DataFrame, df_row2: pd.DataFrame,
                   fault_counts_row1: List[int], fault_counts_row2: List[int],
                   output_path: str, x_max_row1: int = 25, x_max_row2: int = 35):
    """
    绘制 2×4 多子图实验对比图（对应论文 Fig. 10 格式）。
    """
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    fig.subplots_adjust(
        left=0.06, right=0.98, bottom=0.13, top=0.93,
        wspace=0.25, hspace=0.35,
    )

    # 第一行（无 x 轴标签）
    for col, (fault_count, label) in enumerate(zip(fault_counts_row1, ROW1_LABELS)):
        subtitle = f"{label} {fault_count} intermittent fault nodes"
        _draw_one_subplot(axes[0, col], df_row1, fault_count, subtitle,
                          x_max_row1, is_bottom=False, is_left=(col == 0))

    # 第二行（有 x 轴标签）
    for col, (fault_count, label) in enumerate(zip(fault_counts_row2, ROW2_LABELS)):
        subtitle = f"{label} {fault_count} intermittent fault nodes"
        _draw_one_subplot(axes[1, col], df_row2, fault_count, subtitle,
                          x_max_row2, is_bottom=True, is_left=(col == 0))

    # 全局图例（放在图下方）
    handles = []
    for metric, style in METRIC_STYLES.items():
        kw = {
            "color": style["color"],
            "linestyle": style["linestyle"],
            "linewidth": 1.5,
        }
        if style["marker"]:
            kw["marker"] = style["marker"]
            kw["markersize"] = 5
        line, = plt.plot([], [], **kw)
        handles.append(line)

    fig.legend(
        handles, [s["label"] for s in METRIC_STYLES.values()],
        loc="lower center", ncol=5, frameon=True,
        fontsize=9, borderpad=0.6, handlelength=2.5,
        bbox_to_anchor=(0.5, 0.005),
    )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [图表已保存] {output_path}")
