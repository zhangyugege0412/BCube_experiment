"""
核心诊断算法模块。

PMC 模型算法:
  - GWMTN: 生成加权多重测试网络
  - OBmWS: 获取双向 m-权重子图连通分支
  - PMIFDPMC: 概率性多重间歇故障诊断

MM* 模型算法:
  - GWMCN: 生成加权多重比较网络
  - OBmWSWMCN: 获取双向 m-加权子图（基于三角形全 m 验证）
  - PMIFDMM*: 概率性多重间歇故障诊断（MM* 模型）
"""

from collections import deque
from typing import Dict, List, Set, Tuple

from .topology import ABCNetwork
from .diagnosis_model import ABCTestModel, ABCComparisonModel


def _diagnose_from_components(components, network):
    """从连通分量列表执行最大分量诊断逻辑，返回 (fault_free, faulty)。"""
    if not components:
        return set(network.nodes()), set()

    max_size = max(len(c) for c in components)
    largest = [c for c in components if len(c) == max_size]
    sub_la: Set = set(largest[0])

    fault_free: Set = set(sub_la)
    faulty: Set = set()
    for node in sub_la:
        for neighbor in network.neighbors(node):
            if neighbor not in sub_la:
                faulty.add(neighbor)

    all_nodes = set(network.nodes())
    remaining = all_nodes - fault_free - faulty
    fault_free.update(remaining)
    return fault_free, faulty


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
        queue = deque([start])
        visited.add(start)

        while queue:
            current = queue.popleft()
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
        gwmnt = GWMTN(self.network, self.test_model, self.m)
        wmtn = gwmnt.run()

        obmws = OBmWS(wmtn, self.network, self.m)
        components = obmws.run()

        return _diagnose_from_components(components, self.network)


# ============================================================
# MM* 比较模型算法
# ============================================================


class GWMCN:
    """
    Algorithm 1: Generating Weighted Multiple Comparison Network (GWMCN).

    在 m 轮比较中，对每次比较 (u, v, w) 累加结果:
      - 比较结果 = 0 → 权重 +1
      - 比较结果 = 1 → 权重 -1

    初始权重为 0。返回 {(u, v, w): weight} (v < w)。
    """

    def __init__(self, network: ABCNetwork, comparison_model: ABCComparisonModel, m: int):
        self.network = network
        self.comparison_model = comparison_model
        self.m = m

    def run(self) -> Dict[Tuple, int]:
        weights: Dict[Tuple, int] = {}

        for _ in range(self.m):
            syndrome = self.comparison_model.run_one_round()
            for key, result in syndrome.items():
                if key not in weights:
                    weights[key] = 0
                if result == 0:
                    weights[key] += 1
                else:
                    weights[key] -= 1

        return weights


class OBmWSWMCN:
    """
    Algorithm 2: Obtaining Bidirectional m-Weighted Subgraph (OBmWSWMCN).

    寻找所有满足"三角形全 m"条件的可信子图:
      - 对于三角形 (u, v, w)，三次比较的权重必须全部 == m:
        C[(u, v, w)] == m, C[(v, u, w)] == m, C[(w, u, v)] == m
      - 将满足条件的三角形节点通过 Union-Find 合并为连通分量
    """

    def __init__(self, weights: Dict[Tuple, int], network: ABCNetwork, m: int):
        self.weights = weights
        self.network = network
        self.m = m

    def run(self) -> List[Set]:
        m = self.m
        w = self.weights

        # Union-Find 初始化
        parent = {node: node for node in self.network.nodes()}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(x, y):
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[rx] = ry

        # 遍历所有三角形，检查 3 个比较权重是否都 == m
        for u in self.network.nodes():
            neighbors = list(self.network.neighbors(u))
            deg = len(neighbors)
            for i in range(deg):
                v = neighbors[i]
                v_neighbors = set(self.network.neighbors(v))
                for j in range(i + 1, deg):
                    w_ = neighbors[j]
                    if w_ not in v_neighbors:
                        continue

                    # 三次比较的规范化 key (comparator, min, max)
                    key_uvw_ = (u, v, w_) if v < w_ else (u, w_, v)
                    key_vuw_ = (v, u, w_) if u < w_ else (v, w_, u)
                    key_w_uv = (w_, u, v) if u < v else (w_, v, u)

                    if (
                        w.get(key_uvw_, -999) == m
                        and w.get(key_vuw_, -999) == m
                        and w.get(key_w_uv, -999) == m
                    ):
                        union(u, v)
                        union(u, w_)
                        union(v, w_)

        # 收集连通分量
        comp_map: Dict = {}
        for node in self.network.nodes():
            root = find(node)
            if root not in comp_map:
                comp_map[root] = set()
            comp_map[root].add(node)

        return list(comp_map.values())


class PMIFDMM_Star:
    """
    Algorithm 3: Probabilistic Multiple Intermittent Fault Diagnosis
                 under the MM* model (PMIFDMM*).

    步骤:
      1. 通过 GWMCN 生成加权多重比较网络
      2. 通过 OBmWSWMCN 获取可信连通分量
      3. 节点数最大的分量 → 判定为无故障 (fault-free)
      4. 最大分量的邻居节点 → 判定为故障 (faulty)
      5. 其余节点 → 判定为无故障
    """

    def __init__(self, network: ABCNetwork, comparison_model: ABCComparisonModel, m: int):
        self.network = network
        self.comparison_model = comparison_model
        self.m = m

    def run(self) -> Tuple[Set, Set]:
        gwmcn = GWMCN(self.network, self.comparison_model, self.m)
        weights = gwmcn.run()

        obmws = OBmWSWMCN(weights, self.network, self.m)
        components = obmws.run()

        return _diagnose_from_components(components, self.network)
