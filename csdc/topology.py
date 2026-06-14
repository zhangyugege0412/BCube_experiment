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
from itertools import product
from typing import List, Tuple

import networkx as nx


class ABCNetwork(ABC):
    """网络拓扑抽象基类，支持后续扩展其他拓扑。"""

    @abstractmethod
    def _build(self):
        """子类实现拓扑构建逻辑，将节点和边写入 self._graph。"""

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
        return self._graph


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



# ============================================================
# BCube 与 RRect 网络拓扑（BDCN 统一框架下的两种变体）
# ============================================================


class BCube_Network(ABCNetwork):
    """
    BCube 数据中心逻辑拓扑 BC_{n,k}。

    节点地址: (a_k, a_{k-1}, ..., a_0)，每位 a_i ∈ [0, n-1]。
    连边规则: 两个节点相邻当且仅当它们的地址元组中有且仅有一位不同。
    度数: (k+1)(n-1)，即正则图。
    节点数: n^{k+1}。
    """

    def __init__(self, n: int, k: int):
        if n < 2:
            raise ValueError("n 必须 >= 2")
        if k < 0:
            raise ValueError("k 必须 >= 0")
        self.n = n
        self.k = k
        self._graph = nx.Graph()
        self._build()

    def _build(self):
        self._add_nodes()
        self._add_edges()

    def _add_nodes(self):
        for addr in product(range(self.n), repeat=self.k + 1):
            self._graph.add_node(addr)

    def _add_edges(self):
        n = self.n
        for node in list(self._graph.nodes()):
            addr = list(node)
            for pos in range(self.k + 1):
                orig = addr[pos]
                for new_val in range(n):
                    if new_val == orig:
                        continue
                    addr[pos] = new_val
                    neighbor = tuple(addr)
                    if node < neighbor:
                        self._graph.add_edge(node, neighbor)
                addr[pos] = orig



class RRect_Network(ABCNetwork):
    """
    RRect 数据中心逻辑拓扑 RRect_{n,m,k}（BDCN 框架中 ω=nm 的特例）。

    节点地址: (a_k, ..., a_1, a_0)，a_0 ∈ [0, nm-1]，其余 a_i ∈ [0, n-1]。
    令 a_0 = q·n + r，其中 q ∈ [0, m-1], r ∈ [0, n-1]。
    连边规则:
      - Level-0: 同交换机（同 a_k...a_1）下 a_0 不同的节点间全连接 (K_{nm})
      - Level-i (1≤i≤k): 改变 a_i 且允许任意 q，保持 r 不变
    度数: km(n-1) + mn - 1，即正则图。
    节点数: n^k · nm。
    """

    def __init__(self, n: int, m: int, k: int):
        if n < 2:
            raise ValueError("n 必须 >= 2")
        if m < 1:
            raise ValueError("m 必须 >= 1")
        if k < 1:
            raise ValueError("k 必须 >= 1")
        self.n = n
        self.m = m
        self.k = k
        self._graph = nx.Graph()
        self._build()

    def _build(self):
        self._add_nodes()
        self._add_edges()

    def _add_nodes(self):
        nm = self.n * self.m
        for a_0 in range(nm):
            for tail in product(range(self.n), repeat=self.k):
                self._graph.add_node((a_0,) + tail)

    def _add_edges(self):
        n, m, k = self.n, self.m, self.k
        nm = n * m

        for node in list(self._graph.nodes()):
            a_0 = node[0]
            r = a_0 % n

            # Level-0: K_{nm} clique (同 a_k...a_1, 不同 a_0)
            for a_0_new in range(a_0 + 1, nm):
                neighbor = (a_0_new,) + node[1:]
                self._graph.add_edge(node, neighbor)

            # Level-i (1≤i≤k): 改变 a_i，允许任意商 q
            for i in range(1, k + 1):
                a_i = node[i]
                for a_i_new in range(n):
                    if a_i_new == a_i:
                        continue
                    for q_new in range(m):
                        a_0_new = q_new * n + r
                        neighbor_list = list(node)
                        neighbor_list[0] = a_0_new
                        neighbor_list[i] = a_i_new
                        neighbor = tuple(neighbor_list)
                        if node < neighbor:
                            self._graph.add_edge(node, neighbor)



# ============================================================
# 拓扑验证（运行: python csdc/topology.py）
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  BCube / RRect 拓扑生成验证")
    print("=" * 60)

    # --- BCube 验证 ---

    for n, k in [(2, 3), (4, 4)]:
        bc = BCube_Network(n, k)
        expected_degree = (k + 1) * (n - 1)
        expected_nodes = n ** (k + 1)
        actual_degrees = [bc.degree(v) for v in bc.nodes()]
        min_deg, max_deg = min(actual_degrees), max(actual_degrees)
        print(f"\nBCube({n},{k}): "
              f"节点={bc.num_nodes} (期望={expected_nodes}), "
              f"边={bc.num_edges}, "
              f"度数∈[{min_deg},{max_deg}] (期望={expected_degree})")
        assert bc.num_nodes == expected_nodes, \
            f"节点数不匹配: {bc.num_nodes} != {expected_nodes}"
        assert min_deg == max_deg == expected_degree, \
            f"度数验证失败: min={min_deg}, max={max_deg}, expected={expected_degree}"
        print(f"  [PASS] BCube({n},{k}) 验证通过")

    # --- RRect 验证 ---

    for n, m, k in [(2, 5, 2), (2, 7, 2)]:
        rr = RRect_Network(n, m, k)
        expected_degree = k * m * (n - 1) + m * n - 1
        expected_nodes = (n ** k) * n * m
        actual_degrees = [rr.degree(v) for v in rr.nodes()]
        min_deg, max_deg = min(actual_degrees), max(actual_degrees)
        print(f"\nRRect({n},{m},{k}): "
              f"节点={rr.num_nodes} (期望={expected_nodes}), "
              f"边={rr.num_edges}, "
              f"度数∈[{min_deg},{max_deg}] (期望={expected_degree})")
        assert rr.num_nodes == expected_nodes, \
            f"节点数不匹配: {rr.num_nodes} != {expected_nodes}"
        assert min_deg == max_deg == expected_degree, \
            f"度数验证失败: min={min_deg}, max={max_deg}, expected={expected_degree}"
        print(f"  [PASS] RRect({n},{m},{k}) 验证通过")

    print("\n" + "=" * 60)
    print("  所有拓扑验证通过。")
    print("=" * 60)
