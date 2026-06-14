"""
网络拓扑模块 - CSDC Network Topology

严格按照 CSDC 论文 Definition 5 (Logical Structure C_n) 实现。
比特索引采用 1-indexed: x_n x_{n-1} ... x_1。

边构成:
  1. 集群内 K_n (Condition 1): 同交换机不同类服务器互联 → 度数 n-1
  2. 同类型 CQ_n (Condition 2 + switch CQ): 交换机 crossed cube 映射 → 度数 n
  3. 跨类型 rotary (switch CQ 跨类型映射): 每节点 1 条 → 度数 1
  总度数: (n-1) + n + 1 = 2n
"""

from abc import ABC, abstractmethod
from typing import List, Tuple

import networkx as nx


class ABCNetwork(ABC):
    """网络拓扑抽象基类，支持后续扩展其他拓扑。"""

    @abstractmethod
    def nodes(self) -> List:
        """返回所有节点列表。"""

    @abstractmethod
    def edges(self) -> List[Tuple]:
        """返回所有边列表。"""

    @abstractmethod
    def neighbors(self, node) -> List:
        """返回 node 的所有邻居节点。"""

    @abstractmethod
    def degree(self, node) -> int:
        """返回 node 的度数。"""

    @property
    @abstractmethod
    def num_nodes(self) -> int:
        """节点总数。"""

    @property
    @abstractmethod
    def num_edges(self) -> int:
        """边总数。"""


class CSDC_Network(ABCNetwork):
    """
    n 维 CSDC 数据中心的逻辑拓扑 C_n。

    节点表示: (bits, server_type)
      - bits: 整数 0..2^n-1，n 位，LSB 对应 x_1, MSB 对应 x_n
      - server_type: 1..n (论文中的 x / y)

    C_n 是 2n-正则图:
      - N = n × 2^n 节点
      - |E| = n² × 2^n 边
    """

    def __init__(self, n: int):
        if n < 2:
            raise ValueError("n 必须 >= 2")
        self.n = n
        self._graph = nx.Graph()
        self._build()

    # ---- 内部构造 ----

    def _build(self):
        self._add_nodes()
        self._add_intra_cluster_edges()
        self._add_cross_cluster_edges()

    def _add_nodes(self):
        num_switches = 1 << self.n
        for bits in range(num_switches):
            for typ in range(1, self.n + 1):
                self._graph.add_node((bits, typ))

    def _add_intra_cluster_edges(self):
        """Condition 1: 同交换机, 不同类型 → K_n."""
        num_switches = 1 << self.n
        for bits in range(num_switches):
            for t1 in range(1, self.n + 1):
                for t2 in range(t1 + 1, self.n + 1):
                    self._graph.add_edge((bits, t1), (bits, t2))

    def _add_cross_cluster_edges(self):
        """
        跨集群连接（交换机 crossed cube + Condition 2 映射）。

        1. 同类型 CQ_n边: 交换机 CQ 维度 d 映射到同类型服务器
           (bits, t) ↔ (cq_neighbor(bits, d), t) for all d, t
           → 每节点 n 条同类型跨集群边

        2. 跨类型 rotary 边: 维度 t-1 映射 + 类型轮转
           f(bits, t) = (cq_neighbor(bits, t-1), (t%n)+1)
           对 f 的每个偶数长循环取交替边 → 完美匹配
           → 每节点恰好 1 条跨类型边
        """
        n = self.n
        num_switches = 1 << n

        # --- 同类型 CQ_n 边 ---
        for t in range(1, n + 1):
            for bits in range(num_switches):
                for d in range(n):
                    neighbor_bits = self._cq_neighbor(bits, d)
                    if neighbor_bits > bits:
                        self._graph.add_edge((bits, t), (neighbor_bits, t))

        # --- 跨类型 rotary 边: 循环分解 + 交替选边 ---
        def _f(node):
            bits, t = node
            return (self._cq_neighbor(bits, t - 1), (t % n) + 1)

        all_nodes = [(bits, t) for bits in range(num_switches) for t in range(1, n + 1)]
        visited = set()

        for start in all_nodes:
            if start in visited:
                continue
            # 收集循环
            cycle = []
            curr = start
            while curr not in visited:
                visited.add(curr)
                cycle.append(curr)
                curr = _f(curr)
            # 交替选边 (偶数索引位置)
            for i in range(0, len(cycle) - 1, 2):
                u, v = cycle[i], cycle[i + 1]
                if u < v:
                    self._graph.add_edge(u, v)
                else:
                    self._graph.add_edge(v, u)

    def _cq_neighbor(self, x: int, d: int) -> int:
        """
        计算节点 x 在 CQ_n 维度 d 上的邻居 y (0-indexed)。

        规则（对应 tuopu.txt 中的 pair-related 条件）:
        1. 位 d 翻转
        2. 高位 (>d) 不变
        3. 若 d 为偶数, 位 d-1 不变
        4. 对 j = 0 .. d//2 - 1: 低位对 (2j, 2j+1) pair-related
           ~ 定义: 00~00, 10~10, 01~11, 11~01
           即偶数位相同，奇数位翻转当且仅当偶数位为 1
        """
        n = self.n
        y = x ^ (1 << d)

        if d > 0 and (d % 2 == 0):
            if ((x >> (d - 1)) & 1) != ((y >> (d - 1)) & 1):
                y ^= (1 << (d - 1))

        for j in range(d // 2):
            even_pos = 2 * j
            odd_pos = 2 * j + 1

            # 偶数位必须相同
            if ((x >> even_pos) & 1) != ((y >> even_pos) & 1):
                y ^= (1 << even_pos)

            # 奇数位: 若 x 的偶数位为 1 则翻转, 否则不变
            x_even = (x >> even_pos) & 1
            expected_odd = ((x >> odd_pos) & 1) ^ x_even
            if ((y >> odd_pos) & 1) != expected_odd:
                y ^= (1 << odd_pos)

        return y

    # ---- 公共接口 ----

    def nodes(self) -> List:
        return list(self._graph.nodes())

    def edges(self) -> List[Tuple]:
        return list(self._graph.edges())

    def neighbors(self, node) -> List:
        return list(self._graph.neighbors(node))

    def degree(self, node) -> int:
        return self._graph.degree(node)

    @property
    def num_nodes(self) -> int:
        return self._graph.number_of_nodes()

    @property
    def num_edges(self) -> int:
        return self._graph.number_of_edges()

    @property
    def graph(self) -> nx.Graph:
        """返回底层 networkx 图对象。"""
        return self._graph
