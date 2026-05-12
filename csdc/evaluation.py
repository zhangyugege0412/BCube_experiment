"""
评估指标模块。

实现论文中的 5 项核心指标:
  Accuracy, Recall, FNR, G-mean, F1-score
"""

import math
from typing import Set


class MetricsCalculator:
    """计算故障诊断评估指标。"""

    @staticmethod
    def compute(
        predicted_faulty: Set,
        true_faulty: Set,
        all_nodes: Set,
    ) -> dict:
        """
        计算所有评估指标。

        Args:
            predicted_faulty: 算法判定为故障的节点集合
            true_faulty: 真实故障节点集合
            all_nodes: 所有节点集合

        Returns:
            包含 Accuracy, Recall, FNR, G-mean, F1-score 的字典。
        """
        tp = len(predicted_faulty & true_faulty)
        tn = len((all_nodes - predicted_faulty) & (all_nodes - true_faulty))
        fp = len(predicted_faulty - true_faulty)
        fn = len(true_faulty - predicted_faulty)

        total = len(all_nodes)
        accuracy = (tp + tn) / total if total > 0 else 0.0

        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        g_mean = math.sqrt(specificity * recall) if (specificity * recall) > 0 else 0.0

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        return {
            "Accuracy": accuracy,
            "Recall": recall,
            "FNR": fnr,
            "G-mean": g_mean,
            "F1-score": f1,
        }
