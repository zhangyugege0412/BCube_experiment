"""
CSDC 拓扑模块单元测试。

验证 n=7 时生成 896 节点和 6272 边。
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from csdc.topology import CSDC_Network


def test_csdc_topology_n7():
    """验证 n=7 的 CSDC 拓扑: 896 节点, 6272 边, 14-正则。"""
    net = CSDC_Network(7)

    assert net.num_nodes == 896, f"期望 896 节点, 实际 {net.num_nodes}"
    assert net.num_edges == 6272, f"期望 6272 边, 实际 {net.num_edges}"

    # 验证度数统一为 14
    for node in net.nodes():
        deg = net.degree(node)
        assert deg == 14, f"节点 {node} 度数为 {deg}, 期望 14"

    print("PASS: n=7 拓扑验证通过 (896 节点, 6272 边, 14-正则)")


def test_csdc_small_n():
    """验证小规模 n 的基本属性。"""
    for n in [2, 3, 4]:
        net = CSDC_Network(n)
        expected_nodes = n * (1 << n)
        expected_edges = expected_nodes * (2 * n) // 2

        assert net.num_nodes == expected_nodes, f"n={n}: 期望 {expected_nodes} 节点"
        assert net.num_edges == expected_edges, f"n={n}: 期望 {expected_edges} 边"

        # 度数验证
        for node in net.nodes():
            assert net.degree(node) == 2 * n, f"n={n}: 节点 {node} 度数异常"

    print(f"PASS: n=2,3,4 拓扑验证通过")


if __name__ == "__main__":
    test_csdc_topology_n7()
    test_csdc_small_n()
