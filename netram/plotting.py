"""Plotting utilities for Sign(k) visualization."""
from __future__ import annotations

from typing import Optional

from .core import AssortativityResult


def plot_sign_k(
    res: AssortativityResult, 
    ax=None, 
    logx: bool = True, 
    title: Optional[str] = None,
    show: bool = True
):
    """
    Plot Sign(k) diagnostic curve.
    
    Args:
        res: AssortativityResult from profile()
        ax: Matplotlib axes (creates new if None)
        logx: Use log scale for x-axis
        title: Custom title
        show: Call plt.show()
        
    Returns:
        Matplotlib axes
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise ImportError(
            "matplotlib is required for plotting. "
            "Install with: pip install netram[plotting]"
        ) from e

    ks = sorted(res.sign_k.keys())
    ys = [res.sign_k[k] for k in ks]

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))

    ax.axhline(0.0, color='gray', linestyle='--', alpha=0.5, linewidth=1)
    ax.plot(ks, ys, marker="o", linestyle='-', alpha=0.8, color='steelblue')
    
    if logx and len(ks) > 1 and max(ks) > 1:
        ax.set_xscale("log")
    
    ax.set_ylim(-1.1, 1.1)
    ax.set_xlabel("Degree $k$")
    ax.set_ylabel("Sign($k$)")
    
    if title is None:
        title = f"Mixing Profile (RAM={res.ram:.4f}, Pearson={res.pearson:.4f})"
    ax.set_title(title)
    
    ax.grid(True, which="both", ls="-", alpha=0.1)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    if show:
        plt.tight_layout()
        plt.show()
    
    return ax
