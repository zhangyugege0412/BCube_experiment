"""
PMC 故障测试模型模块。

实现 PMC 诊断模型逻辑，支持正常节点和间歇性故障节点的交互。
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

    def is_in_faulty_state(self, node) -> bool:
        """返回 node 当前是否处于故障态。"""
        return self._faulty_states.get(node, False)

    def test(self, tester, target) -> int:
        """
        执行 tester → target 的单次测试。

        Returns:
            0 或 1
        """
        tester_faulty = (
            tester in self.faulty_nodes
            and self._faulty_states.get(tester, False)
        )

        if tester_faulty:
            # tester 处于故障态 → 随机输出
            return self._rng.randint(0, 1)
        else:
            # tester 处于正常态（正常节点 或 间歇故障节点处于正常态）
            if target in self.faulty_nodes and self._faulty_states.get(target, False):
                return 1
            else:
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
