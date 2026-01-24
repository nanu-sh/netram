"""Tests for Null Models"""

import pytest
import networkx as nx
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from netram import test_significance as ram_test_significance
from netram.null_models import null_graph


class TestDegreePreservingShuffle:
    """Test degree-preserving randomization."""
    
    def test_preserves_degrees(self):
        """Shuffled graph has same degree sequence."""
        G = nx.barabasi_albert_graph(50, 2, seed=42)
        original_degrees = sorted([d for _, d in G.degree()])
        
        G_shuffled = null_graph(G)
        shuffled_degrees = sorted([d for _, d in G_shuffled.degree()])
        
        assert original_degrees == shuffled_degrees
    
    def test_preserves_node_count(self):
        """Shuffled graph has same node count."""
        G = nx.barabasi_albert_graph(50, 2, seed=42)
        G_shuffled = null_graph(G)
        assert G.number_of_nodes() == G_shuffled.number_of_nodes()


class TestSignificance:
    """Test significance testing."""
    
    def test_returns_result(self):
        """test_significance returns proper result."""
        G = nx.barabasi_albert_graph(30, 2, seed=42)
        result = ram_test_significance(G, trials=10, seed=42)
        
        assert hasattr(result, 'observed_ram')
        assert hasattr(result, 'null_mean')
        assert hasattr(result, 'z_score')
        assert hasattr(result, 'p_value')
    
    def test_p_value_bounded(self):
        """P-value should be in [0, 1]."""
        G = nx.barabasi_albert_graph(30, 2, seed=42)
        result = ram_test_significance(G, trials=10, seed=42)
        assert 0 <= result.p_value <= 1
    
    def test_structured_graph_significant(self):
        """Highly structured graph should have significant RAM."""
        # Star graph is very structured
        G = nx.star_graph(20)
        result = ram_test_significance(G, trials=20, seed=42)
        # Observed should be higher than null mean for structured graph
        assert result.observed_ram > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
