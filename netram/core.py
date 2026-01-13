"""Core RAM implementation with weighted edge support."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import networkx as nx

from .utils import js_divergence, pearson_corr, spearman_corr
from .null_models import null_graph


@dataclass(frozen=True)
class AssortativityResult:
    """Results from RAM profile computation."""
    ram: float
    pearson: float
    spearman: float
    sign_k: Dict[int, float]
    p_value: Optional[float] = None
    z_score: Optional[float] = None
    null_rams: Optional[List[float]] = None
    meta: Optional[Dict[str, object]] = None


def _edge_iter(G: nx.Graph, weight: Optional[str]):
    """Iterate over edges with optional weight extraction."""
    if weight is None:
        for u, v in G.edges():
            yield u, v, 1.0
    else:
        for u, v, data in G.edges(data=True):
            w = data.get(weight, 1.0)
            try:
                w = float(w)
            except Exception:
                w = 1.0
            yield u, v, w


def _degree_bins(G: nx.Graph) -> Dict[object, int]:
    """Get discrete degree bins (unweighted degree)."""
    return dict(G.degree())


def _conditional_neighbor_degree_distributions(
    G: nx.Graph, weight: Optional[str] = None
) -> Tuple[np.ndarray, Dict[int, int], Dict[int, np.ndarray], np.ndarray, Dict[int, float]]:
    """
    Compute conditional neighbor-degree distributions.
    
    Returns:
        ks: array of unique degrees
        k_to_idx: degree -> index mapping
        Pkprime_given_k: degree k -> distribution over k' indices
        q_kprime: baseline neighbor-degree distribution
        P_end: endpoint/stub distribution over k
    """
    deg = _degree_bins(G)
    ks = sorted(set(deg.values()))
    k_to_idx = {k: i for i, k in enumerate(ks)}
    m = len(ks)

    # Count weighted ordered endpoint pairs (k -> k')
    counts = {k: np.zeros(m, dtype=float) for k in ks}
    end_counts = {k: 0.0 for k in ks}
    total_end = 0.0

    for u, v, w in _edge_iter(G, weight):
        ku = deg[u]
        kv = deg[v]
        iu = k_to_idx[ku]
        iv = k_to_idx[kv]

        # ordered pairs: u->v and v->u
        counts[ku][iv] += w
        counts[kv][iu] += w

        end_counts[ku] += w
        end_counts[kv] += w
        total_end += 2.0 * w

    # Conditional distributions P(k'|k)
    Pkprime_given_k: Dict[int, np.ndarray] = {}
    for k in ks:
        row = counts[k]
        s = row.sum()
        if s <= 0:
            Pkprime_given_k[k] = np.zeros(m, dtype=float)
        else:
            Pkprime_given_k[k] = row / s

    # Baseline neighbor-degree distribution q(k')
    q = np.zeros(m, dtype=float)
    for k in ks:
        q[k_to_idx[k]] = end_counts[k]
    if q.sum() > 0:
        q = q / q.sum()

    # Endpoint distribution over k
    P_end = {k: (end_counts[k] / total_end if total_end > 0 else 0.0) for k in ks}

    return np.array(ks, dtype=int), k_to_idx, Pkprime_given_k, q, P_end


def _sign_k(
    ks: np.ndarray,
    k_to_idx: Dict[int, int],
    Pkprime_given_k: Dict[int, np.ndarray],
    q: np.ndarray,
) -> Dict[int, float]:
    """
    Compute Sign(k) diagnostic in [-1, 1].
    
    Measures whether degree-k nodes connect to higher-degree neighbors (>k)
    vs lower (<k) relative to baseline q(k').
    """
    sign: Dict[int, float] = {}
    for k in ks.tolist():
        p = Pkprime_given_k[k]
        diff = p - q
        # sign(k' - k) weighting
        s = 0.0
        denom = 0.0
        for kprime in ks.tolist():
            i = k_to_idx[kprime]
            w = 1.0 if kprime > k else (-1.0 if kprime < k else 0.0)
            s += w * diff[i]
            denom += abs(diff[i])
        if denom > 0:
            sign[k] = float(np.clip(s / denom, -1.0, 1.0))
        else:
            sign[k] = 0.0
    return sign


def ram_assortativity(G: nx.Graph, weight: Optional[str] = None) -> Tuple[float, Dict[int, float]]:
    """
    Compute RAM = E_{endpoint degree k}[ JS( P(k'|k) || q(k') ) ].
    
    Args:
        G: NetworkX graph
        weight: Optional edge weight attribute
        
    Returns:
        Tuple of (RAM value, Sign(k) dictionary)
    """
    if G.number_of_edges() == 0:
        return 0.0, {}
        
    ks, k_to_idx, Pkprime_given_k, q, P_end = _conditional_neighbor_degree_distributions(G, weight=weight)

    ram = 0.0
    for k in ks.tolist():
        pk = P_end.get(k, 0.0)
        if pk <= 0:
            continue
        p = Pkprime_given_k[k]
        ram += pk * js_divergence(p, q)

    sign_k = _sign_k(ks, k_to_idx, Pkprime_given_k, q)
    return float(ram), sign_k


def edge_degree_lists(G: nx.Graph, weight: Optional[str] = None) -> Tuple[List[float], List[float], List[float]]:
    """Extract edge endpoint degrees as lists."""
    deg = _degree_bins(G)
    xs: List[float] = []
    ys: List[float] = []
    ws: List[float] = []
    for u, v, w in _edge_iter(G, weight):
        xs.append(float(deg[u]))
        ys.append(float(deg[v]))
        ws.append(float(w))
    return xs, ys, ws


def profile(
    G: nx.Graph,
    weight: Optional[str] = None,
    n_null: int = 0,
    null_model: str = "double_edge_swap",
    seed: Optional[int] = None,
    nswap: Optional[int] = None,
) -> AssortativityResult:
    """
    Compute RAM profile with optional significance testing.
    
    Args:
        G: NetworkX graph (directed graphs converted to undirected)
        weight: Edge weight attribute name
        n_null: Number of null model samples (0 to skip)
        null_model: "double_edge_swap" or "configuration"
        seed: Random seed for reproducibility
        nswap: Number of edge swaps per null
        
    Returns:
        AssortativityResult with RAM, Pearson, Spearman, Sign(k), and optional p-value
    """
    if G.is_directed():
        Gu = G.to_undirected(as_view=False)
    else:
        Gu = G

    ram, sign_k = ram_assortativity(Gu, weight=weight)

    x, y, w = edge_degree_lists(Gu, weight=weight)
    pearson = pearson_corr(x, y, w=w)
    spearman = spearman_corr(x, y, w=w)

    p_value = None
    z_score = None
    null_rams = None

    if n_null and n_null > 0:
        null_rams = []
        base_seed = seed
        for i in range(n_null):
            s = None if base_seed is None else (base_seed + i + 1)
            H = null_graph(Gu, model=null_model, seed=s, nswap=nswap)
            r, _ = ram_assortativity(H, weight=weight)
            null_rams.append(float(r))

        mu = float(np.mean(null_rams)) if len(null_rams) else float("nan")
        sd = float(np.std(null_rams, ddof=1)) if len(null_rams) > 1 else float("nan")
        if sd and sd > 0:
            z_score = (ram - mu) / sd

        # Empirical two-sided p-value
        if len(null_rams) > 0:
            obs = abs(ram - mu)
            extreme = sum(1 for r in null_rams if abs(r - mu) >= obs)
            p_value = (extreme + 1) / (len(null_rams) + 1)

    meta = {
        "n": Gu.number_of_nodes(),
        "m": Gu.number_of_edges(),
        "directed_input": bool(G.is_directed()),
        "weight": weight,
        "null_model": null_model if n_null else None,
        "n_null": int(n_null),
    }

    return AssortativityResult(
        ram=float(ram),
        pearson=float(pearson),
        spearman=float(spearman),
        sign_k=sign_k,
        p_value=p_value,
        z_score=z_score,
        null_rams=null_rams,
        meta=meta,
    )
