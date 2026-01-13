"""Utility functions for netram: JS divergence, correlation helpers."""
from __future__ import annotations

import math
from typing import Dict, List

import numpy as np


def _safe_log2(x: float) -> float:
    """Avoid log(0) issues."""
    return math.log2(x) if x > 0.0 else float("-inf")


def js_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    """
    Jensen-Shannon divergence in bits (log base 2), symmetric and bounded [0, 1].
    
    p, q must be nonnegative and sum to 1 (we renormalize defensively).
    """
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    p = np.clip(p, 0.0, None)
    q = np.clip(q, 0.0, None)
    ps = p.sum()
    qs = q.sum()
    if ps <= 0 or qs <= 0:
        return 0.0
    p = p / ps
    q = q / qs
    m = 0.5 * (p + q)

    def kl(a: np.ndarray, b: np.ndarray) -> float:
        a = np.clip(a, 0.0, None)
        b = np.clip(b, eps, None)
        s = a.sum()
        if s <= 0:
            return 0.0
        a = a / s
        mask = a > 0
        if not mask.any():
            return 0.0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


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
