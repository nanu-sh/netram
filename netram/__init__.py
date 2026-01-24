"""
netram: Robust, information-theoretic measure of assortativity for complex networks.

Usage:
    import networkx as nx
    import netram
    
    G = nx.karate_club_graph()
    res = netram.profile(G, n_null=50, seed=0)
    print(res.ram, res.pearson, res.p_value)
"""
from __future__ import annotations

from .core import AssortativityResult, SignificanceResult, profile, test_significance
from .plotting import plot_sign_k

__version__ = "0.1.0"
__all__ = ["AssortativityResult", "SignificanceResult", "profile", "test_significance", "plot_sign_k"]
