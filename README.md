# NetRAM

**A robust, information-theoretic measure of degree assortativity for complex networks.**

> *"Zero means independent. No more negative bias on heavy tails."*

[![PyPI version](https://badge.fury.io/py/netram.svg)](https://badge.fury.io/py/netram)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Why NetRAM?

The classical **Pearson assortativity coefficient** fails on scale-free networks:
- **Heavy-tailed degree distributions** cause systematic negative bias
- **Mixed patterns** (assortative at some degrees, disassortative at others) cancel out

NetRAM uses **Jensen-Shannon divergence** to measure the *statistical dependence* between endpoint degrees, providing:

✅ **Robust to heavy tails** — No moment-based calculations  
✅ **Detects mixed patterns** — No cancellation  
✅ **Rigorous null condition** — RAM = 0 ⟺ degrees are independent  

## Installation

```bash
pip install netram
```

For plotting support:
```bash
pip install netram[plotting]
```

## Quick Start

```python
import networkx as nx
import netram

# Load your network
G = nx.barabasi_albert_graph(1000, 3)

# Compute RAM profile
result = netram.profile(G)

print(f"RAM: {result.ram:.4f}")
print(f"Pearson: {result.pearson:.4f}")
print(f"Spearman: {result.spearman:.4f}")
```

## The Sign(k) Diagnostic

RAM tells you *how much* structure exists. The Sign(k) plot reveals *what kind*:

```python
# Visualize the mixing pattern
netram.plot_profile(result, show=True)
```

- **Positive trend**: Assortative (high connects to high)
- **Negative trend**: Disassortative (hubs connect to leaves)  
- **Non-monotonic**: Mixed patterns (Pearson misses these!)

## Statistical Significance

Test against degree-preserving null models:

```python
sig = netram.test_significance(G, trials=100)

print(f"Observed RAM: {sig.observed_ram:.4f}")
print(f"Null Mean: {sig.null_mean:.4f}")
print(f"Z-Score: {sig.z_score:.2f}")
print(f"P-Value: {sig.p_value:.3f}")
```

## Example: YouTube Social Network

| Metric | Value | Interpretation |
|--------|-------|----------------|
| Spearman ρ | ≈ 0.0 | "Neutral"? |
| **RAM** | **0.10** | Significant structure! |
| Sign(k) plot | V-shaped | Mixed pattern confirmed |

Spearman misses the structure because positive and negative trends cancel out. RAM detects it.

## API Reference

### `netram.profile(G, weight=None) → AssortativityResult`

Compute the RAM profile for a graph.

**Parameters:**
- `G`: NetworkX graph
- `weight`: Edge attribute for weighted analysis (optional)

**Returns:** `AssortativityResult` dataclass with:
- `ram`: Robust Assortativity Metric [0, 1]
- `pearson`: Classical Pearson coefficient [-1, 1]
- `spearman`: Spearman rank correlation [-1, 1]
- `sign_k`: Dict mapping degree → deviation from baseline
- `baseline_dist`: The P_edge distribution
- `n_edges`: Number of edges

### `netram.test_significance(G, trials=50, seed=None) → SignificanceResult`

Test RAM significance against degree-preserving null model.

**Returns:** `SignificanceResult` with z-score and p-value.

### `netram.plot_profile(result, ax=None, show=False)`

Plot the Sign(k) diagnostic.

## Theory

The Robust Assortativity Metric is defined as:

$$R(G) = \sum_{k} P_{edge}(k) \cdot JS\left(P(d_v | d_u = k) \| P_{edge}\right)$$

Where:
- $P_{edge}(k) = \frac{k N_k}{2|E|}$ is the baseline neighbor distribution
- $JS$ is the Jensen-Shannon divergence
- $P(d_v | d_u = k)$ is the conditional neighbor distribution for degree class $k$

**Key Property:** $R(G) = 0$ if and only if endpoint degrees are statistically independent.

## Citation

If you use NetRAM in your research, please cite:

```bibtex
@software{netram,
  author = {nanu-sh},
  title = {NetRAM: Robust Information-Theoretic Network Assortativity},
  year = {2025},
  url = {https://github.com/nanu-sh/netram}
}
```

## License

MIT License - see [LICENSE](LICENSE) for details.
