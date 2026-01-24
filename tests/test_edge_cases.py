"""Edge case tests for RAM implementation."""
from __future__ import annotations

import math
import networkx as nx
import netram


def test_empty_graph():
    """Empty graph should return RAM=0 and nan correlations."""
    G = nx.Graph()
    res = netram.profile(G)
    assert res.ram == 0.0
    assert res.sign_k == {}
    assert math.isnan(res.pearson)
    assert math.isnan(res.spearman)


def test_single_edge():
    """Single edge graph: only one degree class."""
    G = nx.Graph()
    G.add_edge(0, 1)
    res = netram.profile(G)
    import pytest
    assert res.ram == pytest.approx(0.0, abs=1e-10)  # only one degree class -> no dependence
    assert set(res.sign_k.keys()) == {1}
    assert res.sign_k[1] == 0.0


def test_complete_graph_ram_approx_zero():
    """Complete graph has one degree class, so RAM ≈ 0."""
    G = nx.complete_graph(20)
    res = netram.profile(G)
    assert abs(res.ram) < 1e-10  # exactly one degree class


def test_star_graph_ram_positive():
    """Star graph has hub + leaves, should have RAM > 0."""
    G = nx.star_graph(50)  # center degree=50, leaves degree=1
    res = netram.profile(G)
    assert res.ram > 0.0
    print(f"Star graph RAM: {res.ram:.4f}")
