"""
Tests for BioForge generators.
"""

import numpy as np
import pytest
from bioforge import DNAGenerator, ProteinGenerator
from bioforge.models import JC69, K80, HKY85


class TestDNAGenerator:
    """Tests for DNA sequence generation."""
    
    def test_basic_generation(self):
        gen = DNAGenerator(seed=42)
        sequences = gen.generate(n=100, length=50)
        
        assert sequences.shape == (100, 50)
        assert sequences.min() >= 0
        assert sequences.max() <= 3
    
    def test_gc_content(self):
        # High GC
        gen = DNAGenerator(gc_content=0.8, seed=42)
        sequences = gen.generate(n=1000, length=1000)
        
        gc_observed = np.mean((sequences == 1) | (sequences == 2))
        assert 0.75 < gc_observed < 0.85
        
        # Low GC
        gen = DNAGenerator(gc_content=0.2, seed=42)
        sequences = gen.generate(n=1000, length=1000)
        
        gc_observed = np.mean((sequences == 1) | (sequences == 2))
        assert 0.15 < gc_observed < 0.25
    
    def test_onehot_encoding(self):
        gen = DNAGenerator(seed=42)
        onehot = gen.generate(n=10, length=50, encoding="onehot")
        
        assert onehot.shape == (10, 50, 4)
        assert onehot.dtype == np.float32
        # Each position should sum to 1
        assert np.allclose(onehot.sum(axis=2), 1.0)
    
    def test_string_encoding(self):
        gen = DNAGenerator(seed=42)
        strings = gen.generate(n=5, length=20, encoding="string")
        
        assert len(strings) == 5
        assert all(len(s) == 20 for s in strings)
        assert all(set(s).issubset({'A', 'C', 'G', 'T'}) for s in strings)
    
    def test_reproducibility(self):
        gen1 = DNAGenerator(seed=42)
        gen2 = DNAGenerator(seed=42)
        
        seq1 = gen1.generate(n=100, length=50)
        seq2 = gen2.generate(n=100, length=50)
        
        assert np.array_equal(seq1, seq2)
    
    def test_mutation(self):
        gen = DNAGenerator(seed=42)
        original = gen.generate(n=10, length=100)
        
        mutated, positions = gen.mutate(
            original, 
            mutation_rate=0.1, 
            return_positions=True
        )
        
        # Should have some mutations
        assert not np.array_equal(original, mutated)
        # Positions should be returned
        assert len(positions) == 10


class TestProteinGenerator:
    """Tests for protein sequence generation."""
    
    def test_basic_generation(self):
        gen = ProteinGenerator(seed=42)
        sequences = gen.generate(n=100, length=50)
        
        assert sequences.shape == (100, 50)
        assert sequences.min() >= 0
        assert sequences.max() <= 19
    
    def test_onehot_encoding(self):
        gen = ProteinGenerator(seed=42)
        onehot = gen.generate(n=10, length=50, encoding="onehot")
        
        assert onehot.shape == (10, 50, 20)
        assert np.allclose(onehot.sum(axis=2), 1.0)
    
    def test_string_encoding(self):
        gen = ProteinGenerator(seed=42)
        strings = gen.generate(n=5, length=20, encoding="string")
        
        assert len(strings) == 5
        assert all(len(s) == 20 for s in strings)


class TestEvolutionModels:
    """Tests for evolutionary substitution models."""
    
    def test_jc69_rate_matrix(self):
        model = JC69()
        Q = model._Q
        
        # Rows should sum to 0
        assert np.allclose(Q.sum(axis=1), 0)
        # Off-diagonal should be equal
        off_diag = Q[0, 1]
        for i in range(4):
            for j in range(4):
                if i != j:
                    assert np.isclose(Q[i, j], off_diag)
    
    def test_k80_transitions(self):
        model = K80(kappa=4.0)
        Q = model._Q
        
        # Transitions should be kappa times transversions
        transition_rate = Q[0, 2]  # A->G
        transversion_rate = Q[0, 1]  # A->C
        
        assert np.isclose(transition_rate / transversion_rate, 4.0, rtol=0.1)
    
    def test_evolution_changes_sequence(self):
        model = JC69(seed=42)
        gen = DNAGenerator(seed=42)
        
        ancestor = gen.generate(n=1, length=1000)[0]
        descendant = model.evolve_sequence(ancestor, branch_length=0.5)
        
        # Should have some differences
        differences = np.sum(ancestor != descendant)
        assert differences > 0
        # But not too many (branch length 0.5 = ~50% divergence expected)
        assert differences < 800
    
    def test_zero_branch_length(self):
        model = JC69(seed=42)
        gen = DNAGenerator(seed=42)
        
        ancestor = gen.generate(n=1, length=100)[0]
        descendant = model.evolve_sequence(ancestor, branch_length=0.0)
        
        # Should be identical
        assert np.array_equal(ancestor, descendant)


class TestIO:
    """Tests for I/O functions."""
    
    def test_fasta_roundtrip(self, tmp_path):
        from bioforge.io import write_fasta, read_fasta
        
        gen = DNAGenerator(seed=42)
        original = gen.generate(n=10, length=50, encoding="string")
        
        filepath = tmp_path / "test.fa"
        write_fasta(original, filepath)
        loaded = read_fasta(filepath)
        
        assert original == loaded
    
    def test_numpy_roundtrip(self, tmp_path):
        from bioforge.io import to_numpy
        
        gen = DNAGenerator(seed=42)
        sequences = gen.generate(n=100, length=50)
        labels = np.random.randint(0, 2, size=100)
        
        filepath = tmp_path / "test.npz"
        to_numpy(sequences, filepath, labels=labels)
        
        loaded = np.load(filepath)
        assert np.array_equal(loaded['sequences'], sequences)
        assert np.array_equal(loaded['labels'], labels)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
