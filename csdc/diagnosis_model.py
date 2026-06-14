"""
故障测试模型模块。

实现 PMC 诊断模型和 MM* 比较模型，支持正常节点和间歇性故障节点的交互。
概率属性: 间歇性故障节点有 q=0.5 的概率表现为故障态。
"""

import random
from abc import ABC, abstractmethod
from typing import Dict, List, Set, Tuple

from .topology import ABCNetwork


class ABCTestModel(ABC):
    """故障测试模型抽象基类，支持后续扩展不同诊断模型。"""

    @abstractmethod
    def test(self, tester, target) -> int:
        """tester 对 target 执行一次测试，返回 0 或 1。"""

    @abstractmethod
    def run_one_round(self) -> Dict[Tuple, int]:
        """执行一轮完整测试，返回所有有向测试结果 {(u,v): result}。"""

    @abstractmethod
    def reset(self):
        """重置测试模型内部状态。"""


class PMCIntermittentModel(ABCTestModel):
    """
    PMC 模型下的间歇性故障测试模型。

    测试规则:
      - 正常节点测试正常节点 → 恒为 0
      - 正常节点测试故障态节点 → 恒为 1
      - 故障节点作为测试者 → 随机输出 0 或 1

    概率属性:
      - 间歇性故障节点有概率 q 在每轮测试中表现为故障态
      - 当故障节点处于正常态时，其被测试结果与正常节点相同 (0)
    """

    def __init__(
        self,
        network: ABCNetwork,
        faulty_nodes: Set,
        q: float = 0.5,
        seed: int = None,
    ):
        """
        Args:
            network: 网络拓扑
            faulty_nodes: 间歇性故障节点集合
            q: 故障节点表现为故障态的概率 (默认 0.5)
            seed: 随机种子
        """
        self.network = network
        self.faulty_nodes = set(faulty_nodes)
        self.q = q
        self._rng = random.Random(seed)

        # 每轮测试前采样故障态
        self._faulty_states: Dict = {}

    def _sample_states(self):
        """对每个间歇故障节点独立采样其在当前轮的状态。"""
        self._faulty_states = {}
        for node in self.faulty_nodes:
            self._faulty_states[node] = self._rng.random() < self.q

    def _is_faulty(self, node) -> bool:
        return node in self.faulty_nodes and self._faulty_states.get(node, False)

    def is_in_faulty_state(self, node) -> bool:
        return self._is_faulty(node)

    def test(self, tester, target) -> int:
        if self._is_faulty(tester):
            return self._rng.randint(0, 1)
        if self._is_faulty(target):
            return 1
        return 0

    def run_one_round(self) -> Dict[Tuple, int]:
        """
        对网络中所有相邻节点执行双向测试。

        Returns:
            {(u, v): result} 字典，result ∈ {0, 1}
        """
        self._sample_states()
        syndrome = {}
        for u, v in self.network.edges():
            syndrome[(u, v)] = self.test(u, v)
            syndrome[(v, u)] = self.test(v, u)
        return syndrome

    def reset(self):
        """重置内部状态（清空故障态采样）。"""
        self._faulty_states.clear()


# ============================================================
# MM* 比较模型
# ============================================================


class ABCComparisonModel(ABC):
    """MM* 比较模型抽象基类。"""

    @abstractmethod
    def compare(self, comparator, node_v, node_w) -> int:
        """comparator 对其邻居 node_v 和 node_w 执行比较，返回 0 或 1。"""

    @abstractmethod
    def run_one_round(self) -> Dict[Tuple, int]:
        """执行一轮全部三角形比较，返回 {(u, v, w): result}。"""

    @abstractmethod
    def reset(self):
        """重置比较模型内部状态。"""


class MMStarModel(ABCComparisonModel):
    """
    MM* 比较模型下的间歇性故障诊断模型。

    比较逻辑（论文表 2）:
      - 比较器 u 处于正常态:
        - v 和 w 均处于正常态 → 输出 0
        - v 和 w 中至少一个处于故障态 → 输出 1
      - 比较器 u 处于故障态:
        - 无视 v、w 真实状态，随机输出 0 或 1

    概率属性:
      - 间歇性故障节点有概率 q 在每轮表现为故障态
      - 否则表现为正常态
    """

    def __init__(
        self,
        network: ABCNetwork,
        faulty_nodes: Set,
        q: float = 0.5,
        seed: int = None,
    ):
        self.network = network
        self.faulty_nodes = set(faulty_nodes)
        self.q = q
        self._rng = random.Random(seed)
        self._faulty_states: Dict = {}

    def _sample_states(self):
        """对每个间歇故障节点独立采样其在当前轮的状态。"""
        self._faulty_states = {}
        for node in self.faulty_nodes:
            self._faulty_states[node] = self._rng.random() < self.q

    def _is_faulty(self, node) -> bool:
        """返回 node 当前是否处于故障态（正常节点恒为 False）。"""
        if node not in self.faulty_nodes:
            return False
        return self._faulty_states.get(node, False)

    def compare(self, comparator, node_v, node_w) -> int:
        """
        执行 comparator 对 node_v 和 node_w 的一次比较。

        Returns:
            0（v 和 w 状态相同且均正常）或 1（其他情况）。
        """
        if self._is_faulty(comparator):
            return self._rng.randint(0, 1)

        v_faulty = self._is_faulty(node_v)
        w_faulty = self._is_faulty(node_w)
        return 0 if (not v_faulty and not w_faulty) else 1

    def run_one_round(self) -> Dict[Tuple, int]:
        """
        对网络中所有三角形执行一轮比较。

        对每个节点 u，遍历其所有邻居对 (v, w)，执行比较。

        Returns:
            {(u, v, w): result}，其中 u < v < w 仅用于存储规范化，
            语义上 u 是比较器，v 和 w 是被比较的邻居对。
        """
        self._sample_states()
        syndrome = {}

        for u in self.network.nodes():
            neighbors = tuple(self.network.neighbors(u))
            deg = len(neighbors)
            for i in range(deg):
                v = neighbors[i]
                for j in range(i + 1, deg):
                    w = neighbors[j]
                    result = self.compare(u, v, w)
                    syndrome[(u, v, w)] = result

        return syndrome

    def reset(self):
        """重置内部状态。"""
        self._faulty_states.clear()
