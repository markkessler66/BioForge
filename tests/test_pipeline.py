"""
Tests for BioForge simulation pipeline.
"""

import numpy as np
import pytest
from bioforge import (
    SimulationPipeline,
    DNAGenerator,
    phylogenetic_benchmark,
    sequencing_simulation,
    population_genetics_simulation,
)
from bioforge.models import HKY85, GammaRates, IndelModel, JC69


class TestSimulationPipeline:
    """Tests for the main SimulationPipeline class."""
    
    def test_basic_generation(self):
        """Pipeline should generate sequences."""
        pipeline = SimulationPipeline(seed=42).generate(n=100, length=150)
        result = pipeline.run()
        
        assert result.sequences.shape == (100, 150)
        assert result.n_sequences == 100
        assert result.sequence_length == 150
    
    def test_generation_with_evolution(self):
        """Pipeline should chain generation and evolution."""
        pipeline = (
            SimulationPipeline(seed=42)
            .generate(n=100, length=200, gc_content=0.5)
            .evolve(HKY85(kappa=2.0), branch_length=0.1, track_mutations=True)
        )
        
        result = pipeline.run()
        
        assert result.sequences.shape == (100, 200)
        assert result.ancestral is not None
        assert result.mutation_positions is not None
        assert len(result.mutation_positions) == 100
    
    def test_full_pipeline(self):
        """Full pipeline with all stages."""
        pipeline = (
            SimulationPipeline(seed=42)
            .generate(n=50, length=100, gc_content=0.4)
            .evolve(JC69(seed=42), branch_length=0.05)
            .with_indels(insertion_rate=0.01, deletion_rate=0.01)
            .add_noise(platform="illumina", error_rate=1.0)
        )
        
        result = pipeline.run()
        
        assert result.n_sequences == 50
        assert len(result.stage_history) == 4
    
    def test_mutation_tracking(self):
        """Should track mutation positions."""
        pipeline = (
            SimulationPipeline(seed=42)
            .generate(n=10, length=500)
            .evolve(JC69(seed=42), branch_length=0.1, track_mutations=True)
        )
        
        result = pipeline.run()
        
        # Should have mutation positions for each sequence
        assert result.mutation_positions is not None
        assert len(result.mutation_positions) == 10
        
        # Mutations should be actual differences
        for i, positions in enumerate(result.mutation_positions):
            for pos in positions:
                assert result.ancestral[i, pos] != result.sequences[i, pos]
    
    def test_indel_tracking(self):
        """Should track indel events."""
        pipeline = (
            SimulationPipeline(seed=42)
            .generate(n=10, length=200)
            .with_indels(insertion_rate=0.1, deletion_rate=0.1, mean_length=3.0)
        )
        
        result = pipeline.run()
        
        # With high rates, should have some indel events
        assert result.indel_events is not None
    
    def test_custom_stage(self):
        """Should accept custom processing stages."""
        def reverse_sequences(seqs):
            return seqs[:, ::-1]
        
        pipeline = (
            SimulationPipeline(seed=42)
            .generate(n=10, length=100)
            .add_stage(reverse_sequences, name="reverse")
        )
        
        result = pipeline.run()
        
        assert len(result.stage_history) == 2
        assert result.stage_history[1].metadata["name"] == "reverse"
    
    def test_run_with_labels(self):
        """Should generate labels based on mutations."""
        pipeline = (
            SimulationPipeline(seed=42)
            .generate(n=50, length=200)
            .evolve(JC69(), branch_length=0.1)
        )
        
        result = pipeline.run_with_labels()
        
        assert result.labels is not None
        assert len(result.labels) == 50
    
    def test_custom_label_function(self):
        """Should accept custom label function."""
        def binary_mutated(ancestral, evolved):
            # 1 if any mutation, 0 otherwise
            return (ancestral != evolved).any(axis=1).astype(int)
        
        pipeline = (
            SimulationPipeline(seed=42)
            .generate(n=50, length=200)
            .evolve(JC69(), branch_length=0.1)
        )
        
        result = pipeline.run_with_labels(label_func=binary_mutated)
        
        assert result.labels is not None
        assert set(result.labels).issubset({0, 1})
    
    def test_reproducibility(self):
        """Same seed should produce same results."""
        pipeline1 = (
            SimulationPipeline(seed=42)
            .generate(n=100, length=150)
            .evolve(JC69(seed=42), branch_length=0.1)
        )
        
        pipeline2 = (
            SimulationPipeline(seed=42)
            .generate(n=100, length=150)
            .evolve(JC69(seed=42), branch_length=0.1)
        )
        
        result1 = pipeline1.run()
        result2 = pipeline2.run()
        
        assert np.array_equal(result1.sequences, result2.sequences)
    
    def test_pipeline_copy(self):
        """Copy should create independent pipeline."""
        original = (
            SimulationPipeline(seed=42)
            .generate(n=100, length=150)
        )
        
        copy = original.copy()
        
        result1 = original.run()
        result2 = copy.run()
        
        # Different seeds in copy, should produce different results
        assert not np.array_equal(result1.sequences, result2.sequences)
    
    def test_to_dict(self):
        """Result should be convertible to dict."""
        pipeline = (
            SimulationPipeline(seed=42)
            .generate(n=50, length=100)
        )
        
        result = pipeline.run()
        d = result.to_dict()
        
        assert "sequences" in d
        assert "n_sequences" in d
        assert d["n_sequences"] == 50


class TestPrebuiltPipelines:
    """Tests for pre-configured pipeline templates."""
    
    def test_phylogenetic_benchmark(self):
        """phylogenetic_benchmark should produce evolved sequences."""
        pipeline = phylogenetic_benchmark(
            n_sequences=50,
            sequence_length=200,
            divergence=0.1,
            seed=42
        )
        
        result = pipeline.run()
        
        assert result.sequences.shape == (50, 200)
        assert result.ancestral is not None
    
    def test_sequencing_simulation(self):
        """sequencing_simulation should add sequencing errors."""
        pipeline = sequencing_simulation(
            n_sequences=100,
            sequence_length=150,
            platform="illumina",
            seed=42
        )
        
        result = pipeline.run()
        
        assert len(result.stage_history) == 2  # generate + noise
    
    def test_population_genetics_simulation(self):
        """population_genetics_simulation should include indels."""
        pipeline = population_genetics_simulation(
            n_sequences=50,
            sequence_length=500,
            mutation_rate=0.05,
            indel_rate=0.01,
            seed=42
        )
        
        result = pipeline.run()
        
        assert result.indel_events is not None


class TestPipelineErrors:
    """Tests for pipeline error handling."""
    
    def test_empty_pipeline_raises(self):
        """Running empty pipeline should raise error."""
        pipeline = SimulationPipeline(seed=42)
        
        with pytest.raises(ValueError, match="no stages"):
            pipeline.run()
    
    def test_invalid_gc_content_in_generator(self):
        """Invalid GC content should raise error."""
        with pytest.raises(ValueError):
            DNAGenerator(gc_content=1.5)  # Must be 0-1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

