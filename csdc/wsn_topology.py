"""
WSN-DS 网络拓扑模块。

根据论文 Section V-C 的方法，从 WSN-DS 数据集中提取前 1000 个唯一节点，
按 Is_CH 属性分为两组并随机建边，构建 1000 节点的随机拓扑图。
"""

import csv
import os
import random
from typing import List, Set, Tuple

import networkx as nx

from .topology import ABCNetwork


def _load_first_n_unique_nodes(csv_path: str, n: int = 1000):
    """从 WSN-DS CSV 中加载前 n 个唯一节点 ID 和其 Is_CH 属性。"""
    group0 = set()
    group1 = set()

    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            nid = int(row[" id"])
            if nid in group0 or nid in group1:
                continue
            if int(row[" Is_CH"]) == 1:
                group1.add(nid)
            else:
                group0.add(nid)
            if len(group0) + len(group1) >= n:
                break

    return list(group0), list(group1)


class WSN_Network(ABCNetwork):
    """
    WSN-DS 前 1000 节点随机拓扑图。

    按照论文 Section V-C:
      - Is_CH=0 组: 每个节点在组内随机连接 50 条边
      - Is_CH=1 组: 每个节点在组内随机连接 35 条边
      - 两条组之间加 1 条随机边
    """

    def __init__(
        self,
        csv_path: str = None,
        edges_ch0: int = 50,
        edges_ch1: int = 35,
        cross_edges: int = 1,
        seed: int = 42,
    ):
        self.edges_ch0 = edges_ch0
        self.edges_ch1 = edges_ch1
        self.cross_edges = cross_edges
        self.seed = seed
        self._rng = random.Random(seed)

        if csv_path is None:
            csv_path = os.path.join(os.path.dirname(__file__), "WSN-DS.csv")

        self._group0, self._group1 = _load_first_n_unique_nodes(csv_path)
        self._graph = nx.Graph()
        self._build()

    @property
    def group0(self) -> List:
        return list(self._group0)

    @property
    def group1(self) -> List:
        return list(self._group1)

    def _build(self):
        self._add_nodes()
        self._add_intra_group_edges()
        self._add_cross_group_edges()

    def _add_nodes(self):
        for nid in self._group0:
            self._graph.add_node(nid)
        for nid in self._group1:
            self._graph.add_node(nid)

    def _add_intra_group_edges(self):
        self._build_group_edges(self._group0, self.edges_ch0)
        self._build_group_edges(self._group1, self.edges_ch1)

    def _build_group_edges(self, group: Set[int], target_degree: int):
        """为组内每个节点建立恰好 target_degree 条组内随机边。"""
        nodes = list(group)
        remaining = {node: target_degree for node in nodes}

        for node in nodes:
            while remaining[node] > 0:
                candidates = [
                    n2 for n2 in nodes
                    if n2 != node
                    and remaining[n2] > 0
                    and not self._graph.has_edge(node, n2)
                ]
                if not candidates:
                    break
                target = self._rng.choice(candidates)
                self._graph.add_edge(node, target)
                remaining[node] -= 1
                remaining[target] -= 1

    def _add_cross_group_edges(self):
        g0, g1 = list(self._group0), list(self._group1)
        if not g0 or not g1:
            return
        for _ in range(self.cross_edges):
            u = self._rng.choice(g0)
            v = self._rng.choice(g1)
            self._graph.add_edge(u, v)
