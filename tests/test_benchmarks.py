"""
Comprehensive tests for BioForge benchmark datasets.
"""

import numpy as np
import pytest
from bioforge.benchmarks import (
    BenchmarkDataset,
    gc_content_classification,
    promoter_classification,
    motif_discovery_benchmark,
    multi_motif_benchmark,
    snp_detection_benchmark,
    noise_robustness_benchmark,
    phylogenetic_clustering_benchmark,
    list_benchmarks,
    get_benchmark,
)


class TestBenchmarkDataset:
    """Tests for BenchmarkDataset class."""
    
    @pytest.fixture
    def sample_dataset(self):
        """Create a sample benchmark dataset."""
        sequences = np.random.randint(0, 4, size=(100, 50), dtype=np.uint8)
        labels = np.random.randint(0, 3, size=100)
        
        return BenchmarkDataset(
            name="test_dataset",
            description="Test benchmark dataset",
            sequences=sequences,
            labels=labels,
            metadata={"test": True, "difficulty": "easy"},
        )
    
    def test_n_samples(self, sample_dataset):
        """n_samples should return correct count."""
        assert sample_dataset.n_samples == 100
    
    def test_n_classes(self, sample_dataset):
        """n_classes should return unique label count."""
        assert sample_dataset.n_classes == 3
    
    def test_sequence_length(self, sample_dataset):
        """sequence_length should return correct length."""
        assert sample_dataset.sequence_length == 50
    
    def test_train_test_split(self, sample_dataset):
        """train_test_split should partition data."""
        train, test = sample_dataset.train_test_split(test_size=0.2, seed=42)
        
        assert train.n_samples == 80
        assert test.n_samples == 20
        
        # No overlap in sequences
        train_set = set(map(tuple, train.sequences.tolist()))
        test_set = set(map(tuple, test.sequences.tolist()))
        assert len(train_set & test_set) == 0
    
    def test_train_test_split_names(self, sample_dataset):
        """Split datasets should have appropriate names."""
        train, test = sample_dataset.train_test_split()
        
        assert "train" in train.name
        assert "test" in test.name
    
    def test_to_onehot(self, sample_dataset):
        """to_onehot should convert to one-hot encoding."""
        onehot = sample_dataset.to_onehot(n_classes=4)
        
        assert onehot.shape == (100, 50, 4)
        assert onehot.dtype == np.float32
        assert np.allclose(onehot.sum(axis=2), 1.0)
    
    def test_dataset_with_positions(self):
        """Dataset with positions should preserve them in splits."""
        sequences = np.random.randint(0, 4, size=(10, 50), dtype=np.uint8)
        labels = np.random.randint(0, 2, size=10)
        positions = [[5, 10], [3], [], [8, 12, 15], [20], [], [7], [2, 4], [], [11]]
        
        dataset = BenchmarkDataset(
            name="test",
            description="Test",
            sequences=sequences,
            labels=labels,
            metadata={},
            positions=positions,
        )
        
        train, test = dataset.train_test_split(test_size=0.3, seed=42)
        
        assert train.positions is not None
        assert test.positions is not None
        assert len(train.positions) == train.n_samples
        assert len(test.positions) == test.n_samples
    
    def test_dataset_with_ancestral(self):
        """Dataset with ancestral sequences should preserve them."""
        sequences = np.random.randint(0, 4, size=(10, 50), dtype=np.uint8)
        ancestral = np.random.randint(0, 4, size=(10, 50), dtype=np.uint8)
        labels = np.random.randint(0, 2, size=10)
        
        dataset = BenchmarkDataset(
            name="test",
            description="Test",
            sequences=sequences,
            labels=labels,
            metadata={},
            ancestral=ancestral,
        )
        
        train, test = dataset.train_test_split(test_size=0.3, seed=42)
        
        assert train.ancestral is not None
        assert test.ancestral is not None


class TestGCContentClassification:
    """Tests for GC content classification benchmark."""
    
    def test_binary_classification(self):
        """Should create binary classification dataset."""
        dataset = gc_content_classification(
            n_samples=100,
            sequence_length=50,
            n_classes=2,
            seed=42
        )
        
        assert dataset.n_samples == 100
        assert dataset.n_classes == 2
        assert dataset.sequence_length == 50
    
    def test_multiclass_classification(self):
        """Should create multi-class dataset."""
        dataset = gc_content_classification(
            n_samples=300,
            sequence_length=100,
            n_classes=3,
            seed=42
        )
        
        assert dataset.n_classes == 3
    
    def test_gc_content_difference(self):
        """Classes should have different GC content."""
        dataset = gc_content_classification(
            n_samples=1000,
            sequence_length=200,
            n_classes=2,
            seed=42
        )
        
        # Calculate GC for each class
        gc_class_0 = []
        gc_class_1 = []
        
        for i in range(len(dataset.sequences)):
            seq = dataset.sequences[i]
            gc = np.mean((seq == 1) | (seq == 2))
            
            if dataset.labels[i] == 0:
                gc_class_0.append(gc)
            else:
                gc_class_1.append(gc)
        
        mean_gc_0 = np.mean(gc_class_0)
        mean_gc_1 = np.mean(gc_class_1)
        
        # Classes should have distinct GC content
        assert abs(mean_gc_0 - mean_gc_1) > 0.2
    
    def test_metadata(self):
        """Should have appropriate metadata."""
        dataset = gc_content_classification(n_samples=100, seed=42)
        
        assert dataset.metadata["task"] == "classification"
        assert "n_classes" in dataset.metadata
        assert "gc_levels" in dataset.metadata


class TestPromoterClassification:
    """Tests for promoter classification benchmark."""
    
    def test_binary_classification(self):
        """Should create binary dataset."""
        dataset = promoter_classification(
            n_samples=100,
            sequence_length=200,
            seed=42
        )
        
        assert dataset.n_samples == 100
        assert dataset.n_classes == 2
    
    def test_balanced_classes(self):
        """Should have balanced classes."""
        dataset = promoter_classification(
            n_samples=100,
            seed=42
        )
        
        n_positive = np.sum(dataset.labels == 1)
        n_negative = np.sum(dataset.labels == 0)
        
        assert n_positive == 50
        assert n_negative == 50
    
    def test_metadata(self):
        """Should have appropriate metadata."""
        dataset = promoter_classification(n_samples=100, seed=42)
        
        assert dataset.metadata["task"] == "classification"
        assert "motifs" in dataset.metadata


class TestMotifDiscoveryBenchmark:
    """Tests for motif discovery benchmark."""
    
    def test_basic_creation(self):
        """Should create motif discovery dataset."""
        dataset = motif_discovery_benchmark(
            n_samples=100,
            sequence_length=200,
            motif_frequency=0.5,
            seed=42
        )
        
        assert dataset.n_samples == 100
        assert dataset.sequence_length == 200
    
    def test_has_positions(self):
        """Should include motif positions."""
        dataset = motif_discovery_benchmark(
            n_samples=100,
            motif_frequency=1.0,  # All should have motif
            seed=42
        )
        
        assert dataset.positions is not None
        assert len(dataset.positions) == 100
    
    def test_motif_frequency(self):
        """Motif frequency should match expected."""
        dataset = motif_discovery_benchmark(
            n_samples=1000,
            motif_frequency=0.5,
            seed=42
        )
        
        # Count sequences with motifs
        n_with_motif = sum(1 for pos in dataset.positions if len(pos) > 0)
        freq = n_with_motif / 1000
        
        assert 0.4 < freq < 0.6
    
    def test_metadata(self):
        """Should have appropriate metadata."""
        dataset = motif_discovery_benchmark(n_samples=100, seed=42)
        
        assert dataset.metadata["task"] == "motif_discovery"
        assert "motif" in dataset.metadata


class TestMultiMotifBenchmark:
    """Tests for multi-motif benchmark."""
    
    def test_basic_creation(self):
        """Should create multi-motif dataset."""
        dataset = multi_motif_benchmark(
            n_samples=50,
            sequence_length=500,
            n_motifs_per_seq=(1, 3),
            seed=42
        )
        
        assert dataset.n_samples == 50
        assert dataset.positions is not None
    
    def test_labels_count_motifs(self):
        """Labels should count motif instances."""
        dataset = multi_motif_benchmark(
            n_samples=50,
            seed=42
        )
        
        # Labels should match position counts
        for i in range(dataset.n_samples):
            assert dataset.labels[i] == len(dataset.positions[i])
    
    def test_metadata(self):
        """Should have appropriate metadata."""
        dataset = multi_motif_benchmark(n_samples=50, seed=42)
        
        assert dataset.metadata["task"] == "motif_counting"
        assert "motifs" in dataset.metadata


class TestSNPDetectionBenchmark:
    """Tests for SNP detection benchmark."""
    
    def test_basic_creation(self):
        """Should create SNP detection dataset."""
        dataset = snp_detection_benchmark(
            n_samples=100,
            sequence_length=200,
            mutation_rate=0.05,
            seed=42
        )
        
        assert dataset.n_samples == 100
        assert dataset.ancestral is not None
    
    def test_has_mutations(self):
        """Evolved sequences should differ from ancestral."""
        dataset = snp_detection_benchmark(
            n_samples=100,
            mutation_rate=0.1,
            seed=42
        )
        
        # Should have differences
        n_mutations = np.sum(dataset.sequences != dataset.ancestral)
        assert n_mutations > 0
    
    def test_labels_match_mutations(self):
        """Labels should count mutations."""
        dataset = snp_detection_benchmark(
            n_samples=50,
            mutation_rate=0.05,
            seed=42
        )
        
        # Labels should be mutation counts
        for i in range(dataset.n_samples):
            actual_mutations = np.sum(dataset.sequences[i] != dataset.ancestral[i])
            assert dataset.labels[i] == actual_mutations
    
    def test_metadata(self):
        """Should have appropriate metadata."""
        dataset = snp_detection_benchmark(n_samples=50, seed=42)
        
        assert dataset.metadata["task"] == "variant_detection"
        assert "mutation_rate" in dataset.metadata


class TestNoiseRobustnessBenchmark:
    """Tests for noise robustness benchmark."""
    
    def test_returns_multiple_datasets(self):
        """Should return dict of datasets at different error levels."""
        datasets = noise_robustness_benchmark(
            n_samples=100,
            sequence_length=50,
            error_rates=[0.0, 1.0, 2.0],
            seed=42
        )
        
        assert isinstance(datasets, dict)
        assert len(datasets) == 3
        assert "error_0.0x" in datasets
        assert "error_1.0x" in datasets
        assert "error_2.0x" in datasets
    
    def test_clean_baseline(self):
        """Zero error rate should produce clean sequences."""
        datasets = noise_robustness_benchmark(
            n_samples=100,
            error_rates=[0.0, 1.0],
            seed=42
        )
        
        clean = datasets["error_0.0x"]
        noisy = datasets["error_1.0x"]
        
        # Clean should have same labels
        assert np.array_equal(clean.labels, noisy.labels)
    
    def test_same_labels_across_levels(self):
        """All error levels should have same labels."""
        datasets = noise_robustness_benchmark(
            n_samples=100,
            error_rates=[0.0, 0.5, 1.0, 2.0],
            seed=42
        )
        
        labels = datasets["error_0.0x"].labels
        for name, ds in datasets.items():
            assert np.array_equal(ds.labels, labels)


class TestPhylogeneticClusteringBenchmark:
    """Tests for phylogenetic clustering benchmark."""
    
    def test_basic_creation(self):
        """Should create clustering dataset."""
        dataset = phylogenetic_clustering_benchmark(
            n_families=5,
            sequences_per_family=10,
            sequence_length=200,
            seed=42
        )
        
        assert dataset.n_samples == 50
        assert dataset.n_classes == 5
    
    def test_family_sizes(self):
        """Each family should have correct number of sequences."""
        dataset = phylogenetic_clustering_benchmark(
            n_families=4,
            sequences_per_family=25,
            seed=42
        )
        
        # Count per class
        for i in range(4):
            assert np.sum(dataset.labels == i) == 25
    
    def test_within_family_similarity(self):
        """Sequences within family should be more similar than between."""
        dataset = phylogenetic_clustering_benchmark(
            n_families=3,
            sequences_per_family=20,
            within_family_divergence=0.05,
            between_family_divergence=0.5,
            seed=42
        )
        
        # Calculate average within-family and between-family distances
        within_dists = []
        between_dists = []
        
        for i in range(dataset.n_samples):
            for j in range(i + 1, dataset.n_samples):
                dist = np.mean(dataset.sequences[i] != dataset.sequences[j])
                
                if dataset.labels[i] == dataset.labels[j]:
                    within_dists.append(dist)
                else:
                    between_dists.append(dist)
        
        mean_within = np.mean(within_dists)
        mean_between = np.mean(between_dists)
        
        # Within should be smaller
        assert mean_within < mean_between
    
    def test_metadata(self):
        """Should have appropriate metadata."""
        dataset = phylogenetic_clustering_benchmark(n_families=5, seed=42)
        
        assert dataset.metadata["task"] == "clustering"
        assert "n_families" in dataset.metadata


class TestConvenienceFunctions:
    """Tests for benchmark convenience functions."""
    
    def test_list_benchmarks(self):
        """list_benchmarks should return available benchmarks."""
        benchmarks = list_benchmarks()
        
        assert isinstance(benchmarks, list)
        assert len(benchmarks) >= 5
        assert "gc_content_classification" in benchmarks
        assert "motif_discovery_benchmark" in benchmarks
    
    def test_get_benchmark_valid(self):
        """get_benchmark should return requested dataset."""
        dataset = get_benchmark("gc_content_classification", seed=42, n_samples=100)
        
        assert isinstance(dataset, BenchmarkDataset)
        assert dataset.n_samples == 100
    
    def test_get_benchmark_invalid(self):
        """get_benchmark should raise for unknown benchmark."""
        with pytest.raises(ValueError, match="Unknown benchmark"):
            get_benchmark("nonexistent_benchmark")
    
    def test_get_benchmark_with_kwargs(self):
        """get_benchmark should pass kwargs to benchmark function."""
        dataset = get_benchmark(
            "gc_content_classification",
            seed=42,
            n_samples=300,  # Divisible by 3 classes
            n_classes=3
        )
        
        assert dataset.n_samples == 300
        assert dataset.n_classes == 3


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

