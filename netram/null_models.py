"""Null model generation for significance testing."""
from __future__ import annotations

import random
from typing import Optional

import networkx as nx


def null_graph(
    G: nx.Graph,
    model: str = "double_edge_swap",
    seed: Optional[int] = None,
    nswap: Optional[int] = None,
    max_tries: Optional[int] = None,
) -> nx.Graph:
    """
    Generate a null graph with preserved degree sequence.
    
    Args:
        G: Input graph
        model: "double_edge_swap" (recommended) or "configuration" (approximate)
        seed: Random seed
        nswap: Number of edge swaps
        max_tries: Maximum swap attempts
        
    Returns:
        Randomized graph with same degree sequence
    """
    if seed is not None:
        random.seed(seed)

    model = model.lower().strip()
    
    if model == "double_edge_swap":
        H = G.copy()
        if H.number_of_edges() < 4:
            return H
        if nswap is None:
            nswap = 10 * max(1, H.number_of_edges())
        if max_tries is None:
            max_tries = 100 * max(1, nswap)
        try:
            nx.double_edge_swap(H, nswap=nswap, max_tries=max_tries, seed=seed)
        except (nx.NetworkXError, nx.NetworkXAlgorithmError):
            pass
        return H

    if model == "configuration":
        deg = [d for _, d in G.degree()]
        M = nx.configuration_model(deg, seed=seed)
        H = nx.Graph(M)  # removes parallel edges
        H.remove_edges_from(nx.selfloop_edges(H))
        H = nx.convert_node_labels_to_integers(H, first_label=0)
        return H

    raise ValueError(f"Unknown null model: {model}")
