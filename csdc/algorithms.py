"""
核心诊断算法模块。

实现论文中的三个算法:
  - Algorithm 2 (GWMTN): 生成加权多重测试网络
  - Algorithm 3 (OBmWS): 获取双向 m-权重子图连通分支
  - Algorithm 1 (PMIFDPMC): 概率性多重间歇故障诊断
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Set, Tuple

from .topology import ABCNetwork
from .pmc_model import ABCTestModel


def _node_id(node) -> int:
    """将节点 (bits, type) 映射为整数 ID，用于高效索引。"""
    return node[0] * 256 + node[1]


class GWMTN:
    """
    Algorithm 2: Generating Weighted Multiple Test Network (GWMTN).

    在 m 轮测试中，对每条有向测试边累加权重:
      - 测试结果为 0 → 权重 +1
      - 测试结果为 1 → 权重 -1

    初始权重为 0。返回的 WMTN 为 {(u, v): weight} 字典。
    """

    def __init__(self, network: ABCNetwork, test_model: ABCTestModel, m: int):
        self.network = network
        self.test_model = test_model
        self.m = m

    def run(self) -> Dict[Tuple, int]:
        """执行 m 轮测试，返回加权多重测试网络。"""
        weights: Dict[Tuple, int] = {}

        # 初始化所有权重为 0
        for u, v in self.network.edges():
            weights[(u, v)] = 0
            weights[(v, u)] = 0

        for _ in range(self.m):
            syndrome = self.test_model.run_one_round()
            for (u, v), result in syndrome.items():
                if result == 0:
                    weights[(u, v)] += 1
                else:
                    weights[(u, v)] -= 1

        return weights


class OBmWS:
    """
    Algorithm 3: Obtaining Bidirectional m-Weighted Subgraph (OBmWS).

    在 WMTN 中寻找所有双向权重均为 m 的连通分支。
    仅当 ET(h,j) == m 且 ET(j,h) == m 时，边才属于子图。
    """

    def __init__(self, wmtn: Dict[Tuple, int], network: ABCNetwork, m: int):
        self.wmtn = wmtn
        self.network = network
        self.m = m

    def run(self) -> List[Set]:
        """
        返回所有双向 m-权重连通分支的节点集列表。

        使用 BFS，仅沿双向权重均为 m 的边遍历。
        """
        visited: Set = set()
        components: List[Set] = []

        for node in self.network.nodes():
            if node in visited:
                continue

            # BFS 寻找连通分支
            comp = self._bfs_component(node, visited)
            if comp:
                components.append(comp)

        return components

    def _bfs_component(self, start, visited: Set) -> Set:
        """从 start 出发，沿双向 m-权重边 BFS 收集连通分支。"""
        comp = {start}
        queue = [start]
        visited.add(start)

        while queue:
            current = queue.pop(0)
            for neighbor in self.network.neighbors(current):
                if neighbor in visited:
                    continue
                # 检查双向权重是否均为 m
                if (
                    self.wmtn.get((current, neighbor), -999) == self.m
                    and self.wmtn.get((neighbor, current), -999) == self.m
                ):
                    visited.add(neighbor)
                    comp.add(neighbor)
                    queue.append(neighbor)

        return comp


class PMIFDPMC:
    """
    Algorithm 1: Probabilistic Multiple Intermittent Fault Diagnosis
                 under the PMC model (PMIFDPMC).

    步骤:
      1. 通过 GWMTN 生成加权多重测试网络
      2. 通过 OBmWS 获取双向 m-权重子图连通分支
      3. 节点数最大的连通分支 → 判定为无故障 (fault-free)
      4. 最大分支的邻居节点 → 判定为故障 (faulty)
      5. 其余节点 → 判定为无故障
    """

    def __init__(self, network: ABCNetwork, test_model: ABCTestModel, m: int):
        self.network = network
        self.test_model = test_model
        self.m = m

    def run(self) -> Tuple[Set, Set]:
        """
        执行诊断，返回 (fault_free_nodes, faulty_nodes)。
        """
        # Step 2: GWMTN
        gwmnt = GWMTN(self.network, self.test_model, self.m)
        wmtn = gwmnt.run()

        # Step 3: OBmWS
        obmws = OBmWS(wmtn, self.network, self.m)
        components = obmws.run()

        if not components:
            # 没有双向 m-权重连通分支：所有节点判为无故障
            return set(self.network.nodes()), set()

        # Step 4: 找出节点数最大的连通分支 (只取一个，不合并)
        max_size = max(len(c) for c in components)
        largest_components = [c for c in components if len(c) == max_size]
        sub_la: Set = set(largest_components[0])

        # Step 5: 最大分支节点 → fault-free
        fault_free: Set = set(sub_la)

        # Step 6: 最大分支的邻居 → faulty
        faulty: Set = set()
        for node in sub_la:
            for neighbor in self.network.neighbors(node):
                if neighbor not in sub_la:
                    faulty.add(neighbor)

        # Step 7: 其余节点 → fault-free
        all_nodes = set(self.network.nodes())
        remaining = all_nodes - fault_free - faulty
        fault_free.update(remaining)

        return fault_free, faulty
