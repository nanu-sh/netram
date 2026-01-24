"""Utility functions for netram: JS divergence, correlation helpers."""
from __future__ import annotations

import math
from typing import Dict, List

import numpy as np


def _safe_log2(x: float) -> float:
    """Avoid log(0) issues."""
    return math.log2(x) if x > 0.0 else float("-inf")


def _kl_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> np.ndarray | float:
    """Compute KL(P || Q) in bits, with broadcasting.

    Notes:
        - Treats entries where p == 0 as contributing 0 (by continuity).
        - Avoids adding eps inside the log term to prevent a positive bias when p == q.
    """
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)

    # Non-negativity
    p = np.clip(p, 0.0, None)
    q = np.clip(q, 0.0, None)

    # Normalize p (row-wise when 2D)
    if p.ndim == 1:
        ps = p.sum()
        if ps <= 0:
            return 0.0
        p = p / ps
    else:
        ps = p.sum(axis=1, keepdims=True)
        ps = np.where(ps > 0, ps, 1.0)
        p = p / ps

    # Guard against zeros in q to keep p/q safe
    q = np.clip(q, eps, None)

    # Compute p * log2(p/q) safely; define 0 * log(0/q) = 0
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(p > 0, p / q, 1.0)  # log2(1)=0 where p==0
        term = np.where(p > 0, p * np.log2(ratio), 0.0)

    if p.ndim == 1:
        return float(term.sum())
    return term.sum(axis=1)


def js_divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray | float:
    """
    Jensen-Shannon divergence in bits (log base 2).
    
    Supports broadcasting:
    - If p is 2D (N x M) and q is 1D (M,), pairwise JS(p_i || q) is returned (shape N,).
    - If both 1D, returns float.
    """
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    
    # If p is 2D and q is 1D, broadcast q
    if p.ndim == 2 and q.ndim == 1:
        q = q[None, :]

    # Normalize q once if it's 1D, or row-wise if 2D
    if q.ndim == 1:
        q = q / q.sum()
    else:
        qs = q.sum(axis=1, keepdims=True)
        qs[qs <= 0] = 1.0
        q = q / qs

    # Normalize p
    if p.ndim == 1:
        if p.sum() > 0:
            p = p / p.sum()
    else:
        ps = p.sum(axis=1, keepdims=True)
        ps[ps <= 0] = 1.0
        p = p / ps
        
    m = 0.5 * (p + q)
    return 0.5 * _kl_divergence(p, m) + 0.5 * _kl_divergence(q, m)


def ranks_with_ties(x: List[float]) -> List[float]:
    """
    Average ranks for ties, 1..n (standard Spearman).
    """
    n = len(x)
    order = sorted(range(n), key=lambda i: x[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and x[order[j + 1]] == x[order[i]]:
            j += 1
        # average rank for i..j in 1-based indexing
        avg = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def pearson_corr(x: List[float], y: List[float], w: List[float] | None = None) -> float:
    """Weighted Pearson correlation coefficient."""
    if len(x) == 0:
        return float("nan")
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if w is None:
        w = np.ones_like(x)
    else:
        w = np.asarray(w, dtype=float)
    ws = w.sum()
    if ws <= 0:
        return float("nan")
    mx = float((w * x).sum() / ws)
    my = float((w * y).sum() / ws)
    vx = float((w * (x - mx) ** 2).sum() / ws)
    vy = float((w * (y - my) ** 2).sum() / ws)
    if vx <= 0 or vy <= 0:
        return float("nan")
    cov = float((w * (x - mx) * (y - my)).sum() / ws)
    return cov / math.sqrt(vx * vy)


def spearman_corr(x: List[float], y: List[float], w: List[float] | None = None) -> float:
    """
    Spearman rank correlation.
    
    Fast path: uses scipy.stats.spearmanr when unweighted and scipy is available.
    Fallback: rank manually, then weighted Pearson on ranks.
    """
    if len(x) == 0:
        return float("nan")

    # Fast path: SciPy spearmanr when unweighted
    if w is None:
        try:
            from scipy.stats import spearmanr  # type: ignore
            r, _ = spearmanr(x, y)
            return float(r)
        except Exception:
            pass

    # Fallback: rank manually, then weighted Pearson on ranks
    rx = ranks_with_ties(list(x))
    ry = ranks_with_ties(list(y))
    return pearson_corr(rx, ry, w=w)
