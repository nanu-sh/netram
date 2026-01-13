"""Test weighted edge support."""
from __future__ import annotations

import networkx as nx
import netram


def test_weighted_edges():
    """Weighted edges should work."""
    G = nx.Graph()
    G.add_edge(0, 1, attention=0.9)
    G.add_edge(1, 2, attention=0.1)
    res = netram.profile(G, weight="attention")
    assert res.ram >= 0.0
