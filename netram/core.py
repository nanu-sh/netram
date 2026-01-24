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


@dataclass(frozen=True)
class SignificanceResult:
    """Results from significance testing."""
    observed_ram: float
    null_mean: float
    z_score: float
    p_value: float
    n_trials: int


def _degree_bins(G: nx.Graph) -> Dict[object, int]:
    """Get discrete degree bins (unweighted degree)."""
    return dict(G.degree())


def _construct_mixing_distribution(
    G: nx.Graph, weight: Optional[str] = None
) -> Tuple[np.ndarray, np.ndarray, Dict[int, int]]:
    """
    Construct the joint mixing matrix (k -> k') using vectorization where possible.
    
    Returns:
        M: |k| x |k| mixing matrix where M_ij is weight of edges between k_i and k_j
        ks: unique degrees array
        k_to_idx: mapping from degree to index
    """
    deg = _degree_bins(G)
    ks = np.array(sorted(set(deg.values())), dtype=int)
    k_to_idx = {k: i for i, k in enumerate(ks)}
    m = len(ks)

    M = np.zeros((m, m), dtype=float)

    # Extract edge data
    # G.edges(data=True) is efficient for sparse iteration
    # For very large graphs, this loop is still the bottleneck but improved over previous logic
    if weight is None:
        for u, v in G.edges():
            ki, kj = k_to_idx[deg[u]], k_to_idx[deg[v]]
            M[ki, kj] += 1
            M[kj, ki] += 1
    else:
        for u, v, w in G.edges.data(weight, default=1.0):
            try:
                w_val = float(w)
            except (ValueError, TypeError):
                w_val = 1.0
            ki, kj = k_to_idx[deg[u]], k_to_idx[deg[v]]
            M[ki, kj] += w_val
            M[kj, ki] += w_val
            
    return M, ks, k_to_idx


def _sign_k(
    ks: np.ndarray,
    Pkprime_given_k: np.ndarray,
    q: np.ndarray,
) -> Dict[int, float]:
    """
    Vectorized Sign(k) diagnostic.
    """
    # Create pairwise comparison matrix S where S_ij = sgn(kj - ki)
    # Using broadcasting: cols (kj) - rows (ki)
    # 1 if kj > ki, -1 if kj < ki, 0 if kj = ki
    # ks is (m,), broadcast to (m, m)
    
    # diff[i, :] is P(k'|ki) - q(k')
    diff = Pkprime_given_k - q[None, :]
    
    # We want for each i: sum_j sgn(kj - ki) * diff[i, j] / sum_j |diff[i, j]|
    
    # Weights matrix W_ij = sgn(kj - ki)
    kj_grid, ki_grid = np.meshgrid(ks, ks)
    W = np.sign(kj_grid - ki_grid)
    
    # Numerator: sum over j of W_ij * diff_ij
    num = np.sum(W * diff, axis=1)
    
    # Denominator: sum over j of |diff_ij|
    denom = np.sum(np.abs(diff), axis=1)
    
    # Handle zero denominator
    with np.errstate(divide='ignore', invalid='ignore'):
        result = np.where(denom > 0, num / denom, 0.0)
        
    result = np.clip(result, -1.0, 1.0)
    
    return {k: float(v) for k, v in zip(ks, result)}


def ram_assortativity(G: nx.Graph, weight: Optional[str] = None) -> Tuple[float, Dict[int, float]]:
    """
    Compute RAM using vectorized operations.
    """
    if G.number_of_edges() == 0:
        return 0.0, {}
        
    M, ks, k_to_idx = _construct_mixing_distribution(G, weight=weight)
    
    # Total stub weight / 2 (since M counts both directions)
    # Actually M sums to 2 * total_edge_weight
    total_weight = M.sum()
    if total_weight <= 0:
        return 0.0, {}

    # P_end(k) is stub distribution (marginal of M)
    # sum along rows gives total weight incident to degree class k
    stub_weights = M.sum(axis=1)
    P_end = stub_weights / total_weight
    
    # Baseline q(k') is exactly P_end(k') for undirected graphs
    q = P_end
    
    # Conditional distributions P(k'|k) = M_ij / sum_j M_ij
    # Add epsilon to avoid div by zero for empty degree classes (unlikely in connected comps)
    row_sums = stub_weights[:, None]
    # Handle rows with 0 sum (though they shouldn't exist for valid nodes)
    row_sums[row_sums == 0] = 1.0
    Pkprime_given_k = M / row_sums
    
    # Calculate JS divergences for all rows against q
    # js_divergence supports broadcasting: (N, M) vs (M,) -> (N,)
    js_vals = js_divergence(Pkprime_given_k, q)
    
    # RAM is expectation of JS over P_end
    ram = float(np.sum(P_end * js_vals))
    
    sign_k = _sign_k(ks, Pkprime_given_k, q)
    
    return ram, sign_k


def edge_degree_lists(G: nx.Graph, weight: Optional[str] = None) -> Tuple[List[float], List[float], List[float]]:
    """Extract edge endpoint degrees as lists.

    For undirected graphs, we include both directions (u->v and v->u) so that
    correlations reflect the full set of edge endpoints, consistent with how
    RAM counts ordered endpoint pairs.
    """
    deg = _degree_bins(G)
    xs: List[float] = []
    ys: List[float] = []
    ws: List[float] = []
    
    if weight is None:
        for u, v in G.edges():
            du, dv = float(deg[u]), float(deg[v])
            # u -> v
            xs.append(du)
            ys.append(dv)
            ws.append(1.0)
            # v -> u (symmetric)
            xs.append(dv)
            ys.append(du)
            ws.append(1.0)
            
    else:
        for u, v, w in G.edges.data(weight, default=1.0):
            try:
                w_val = float(w)
            except (ValueError, TypeError):
                w_val = 1.0
            
            du, dv = float(deg[u]), float(deg[v])
            # u -> v
            xs.append(du)
            ys.append(dv)
            ws.append(w_val)
            # v -> u (symmetric)
            xs.append(dv)
            ys.append(du)
            ws.append(w_val)
            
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


def test_significance(
    G: nx.Graph,
    trials: int = 50,
    seed: Optional[int] = None,
    nswap: Optional[int] = None,
) -> SignificanceResult:
    """
    Test RAM significance against degree-preserving null model.
    """
    if G.is_directed():
        Gu = G.to_undirected(as_view=False)
    else:
        Gu = G
        
    observed_ram, _ = ram_assortativity(Gu)
    
    null_rams = []
    base_seed = seed
    for i in range(trials):
        s = None if base_seed is None else (base_seed + i + 1)
        H = null_graph(Gu, seed=s, nswap=nswap)
        r, _ = ram_assortativity(H)
        null_rams.append(r)
        
    if not null_rams:
         return SignificanceResult(observed_ram, float('nan'), float('nan'), float('nan'), trials)

    mu = float(np.mean(null_rams))
    sd = float(np.std(null_rams, ddof=1)) if len(null_rams) > 1 else 0.0
    
    z_score = 0.0
    if sd > 0:
        z_score = (observed_ram - mu) / sd
    
    # p-value
    obs = abs(observed_ram - mu)
    extreme = sum(1 for r in null_rams if abs(r - mu) >= obs)
    p_value = (extreme + 1) / (len(null_rams) + 1)
    
    return SignificanceResult(
        observed_ram=observed_ram,
        null_mean=mu,
        z_score=z_score,
        p_value=p_value,
        n_trials=trials
    )
