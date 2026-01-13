"""Core tests for netram."""
from __future__ import annotations

import networkx as nx
import netram


def test_profile_runs():
    """Basic profile should work on karate club."""
    G = nx.karate_club_graph()
    res = netram.profile(G)
    assert res.ram >= 0.0
    assert "n" in (res.meta or {})


def test_nulls_runs():
    """Null model testing should work."""
    G = nx.karate_club_graph()
    res = netram.profile(G, n_null=5, null_model="double_edge_swap", seed=0)
    assert res.null_rams is not None
    assert len(res.null_rams) == 5
    assert res.p_value is not None


def test_sign_k_bounds():
    """Sign(k) values should be in [-1, 1]."""
    G = nx.karate_club_graph()
    res = netram.profile(G)
    assert all(-1.0 <= v <= 1.0 for v in res.sign_k.values())
