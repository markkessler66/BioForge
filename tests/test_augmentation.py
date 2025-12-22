"""
Comprehensive tests for BioForge augmentation utilities.
"""

import numpy as np
import pytest
from bioforge import DNAGenerator
from bioforge.augmentation import (
    SequenceAugmenter,
    AugmentationResult,
    reverse_complement,
    one_hot_encode,
    index_encode,
    string_encode,
)


class TestSequenceAugmenter:
    """Tests for SequenceAugmenter class."""
    
    @pytest.fixture
    def sequences(self):
        """Generate test sequences."""
        gen = DNAGenerator(seed=42)
        return gen.generate(n=100, length=50, encoding="index")
    
    @pytest.fixture
    def augmenter(self):
        """Create augmenter with fixed seed."""
        return SequenceAugmenter(seed=42)
    
    def test_reverse_complement_shape(self, sequences, augmenter):
        """Reverse complement should preserve shape."""
        result = augmenter.reverse_complement(sequences, p=1.0)
        
        assert result.shape == sequences.shape
    
    def test_reverse_complement_is_reversible(self, sequences, augmenter):
        """Applying reverse complement twice should give original."""
        rc = augmenter.reverse_complement(sequences, p=1.0)
        original = augmenter.reverse_complement(rc, p=1.0)
        
        assert np.array_equal(sequences, original)
    
    def test_reverse_complement_probability(self, sequences, augmenter):
        """p=0.5 should transform approximately half the sequences."""
        result = augmenter.reverse_complement(sequences, p=0.5)
        
        # Count how many sequences were transformed
        n_changed = 0
        for i in range(len(sequences)):
            if not np.array_equal(sequences[i], result[i]):
                n_changed += 1
        
        # Should be roughly 50% (allow wide margin for randomness)
        assert 20 < n_changed < 80
    
    def test_random_mutation_introduces_changes(self, sequences, augmenter):
        """Random mutation should modify sequences."""
        result = augmenter.random_mutation(sequences, rate=0.1)
        
        # Should have some differences
        n_diffs = np.sum(sequences != result)
        assert n_diffs > 0
        
        # But not all positions
        assert n_diffs < sequences.size
    
    def test_random_mutation_rate(self, sequences, augmenter):
        """Mutation rate should approximately match expected."""
        result = augmenter.random_mutation(sequences, rate=0.05, transition_bias=1.0)
        
        # Calculate observed mutation rate
        mutation_rate = np.mean(sequences != result)
        
        # Should be close to 5% (allow margin)
        assert 0.02 < mutation_rate < 0.10
    
    def test_random_mutation_transition_bias(self, sequences, augmenter):
        """Higher transition bias should produce more transitions."""
        # High bias
        result_high = augmenter.random_mutation(sequences, rate=0.2, transition_bias=10.0)
        
        # Reset augmenter for fair comparison
        augmenter2 = SequenceAugmenter(seed=43)
        result_low = augmenter2.random_mutation(sequences, rate=0.2, transition_bias=0.1)
        
        # Count transitions vs transversions
        def count_transitions(orig, mutated):
            transitions = 0
            transversions = 0
            for i in range(orig.shape[0]):
                for j in range(orig.shape[1]):
                    if orig[i, j] != mutated[i, j]:
                        # Transitions: A<->G (0<->2), C<->T (1<->3)
                        if (orig[i, j], mutated[i, j]) in [(0, 2), (2, 0), (1, 3), (3, 1)]:
                            transitions += 1
                        else:
                            transversions += 1
            return transitions, transversions
        
        ti_high, tv_high = count_transitions(sequences, result_high)
        ti_low, tv_low = count_transitions(sequences, result_low)
        
        # High bias should have higher ti/tv ratio
        if tv_high > 0 and tv_low > 0:
            ratio_high = ti_high / tv_high
            ratio_low = ti_low / tv_low
            assert ratio_high > ratio_low
    
    def test_kmer_shuffle_preserves_composition(self, sequences, augmenter):
        """K-mer shuffle should preserve mononucleotide composition for k=1."""
        result = augmenter.kmer_shuffle(sequences, k=1)
        
        # Composition should be identical
        for i in range(len(sequences)):
            for base in range(4):
                assert np.sum(sequences[i] == base) == np.sum(result[i] == base)
    
    def test_kmer_shuffle_changes_order(self, sequences, augmenter):
        """K-mer shuffle should change sequence order."""
        result = augmenter.kmer_shuffle(sequences, k=1)
        
        # At least some sequences should be different
        n_changed = sum(
            not np.array_equal(sequences[i], result[i])
            for i in range(len(sequences))
        )
        assert n_changed > 0
    
    def test_mask_random_output_shape(self, sequences, augmenter):
        """Mask random should return masked sequences and labels."""
        masked, labels = augmenter.mask_random(sequences, mask_rate=0.15)
        
        assert masked.shape == sequences.shape
        assert labels.shape == sequences.shape
    
    def test_mask_random_mask_value(self, sequences, augmenter):
        """Masked positions should have mask value."""
        mask_value = 4
        masked, labels = augmenter.mask_random(
            sequences, 
            mask_rate=0.15, 
            mask_value=mask_value,
            random_value_rate=0.0,
            keep_original_rate=0.0
        )
        
        # All positions where labels != -100 should have mask_value or original
        mask_positions = labels != -100
        masked_values = masked[mask_positions]
        
        # Most should be mask_value (with some random/keep exceptions)
        assert np.sum(masked_values == mask_value) > 0
    
    def test_mask_random_labels(self, sequences, augmenter):
        """Labels should contain original values at masked positions."""
        masked, labels = augmenter.mask_random(sequences, mask_rate=0.15)
        
        mask_positions = labels != -100
        
        # Labels at masked positions should be original values
        assert np.array_equal(labels[mask_positions], sequences[mask_positions])
    
    def test_crop_reduces_length(self, sequences, augmenter):
        """Crop should reduce sequence length."""
        target_length = 30
        result = augmenter.crop(sequences, target_length=target_length, mode="random")
        
        assert result.shape == (100, 30)
    
    def test_crop_modes(self, sequences, augmenter):
        """Different crop modes should extract different regions."""
        target_length = 20
        
        result_start = augmenter.crop(sequences, target_length, mode="start")
        result_end = augmenter.crop(sequences, target_length, mode="end")
        result_center = augmenter.crop(sequences, target_length, mode="center")
        
        # Start mode should match beginning
        assert np.array_equal(result_start, sequences[:, :20])
        
        # End mode should match end
        assert np.array_equal(result_end, sequences[:, -20:])
        
        # Center mode should match middle
        start = (50 - 20) // 2
        assert np.array_equal(result_center, sequences[:, start:start+20])
    
    def test_crop_invalid_mode_raises(self, sequences, augmenter):
        """Invalid crop mode should raise error."""
        with pytest.raises(ValueError):
            augmenter.crop(sequences, target_length=30, mode="invalid")
    
    def test_crop_longer_than_sequence(self, sequences, augmenter):
        """Cropping to longer than sequence length should return copy."""
        result = augmenter.crop(sequences, target_length=100)
        
        assert np.array_equal(result, sequences)
    
    def test_pad_increases_length(self, sequences, augmenter):
        """Pad should increase sequence length."""
        target_length = 80
        result = augmenter.pad(sequences, target_length=target_length, pad_value=0)
        
        assert result.shape == (100, 80)
    
    def test_pad_modes(self, sequences, augmenter):
        """Different pad modes should place padding differently."""
        target_length = 60
        
        result_end = augmenter.pad(sequences, target_length, mode="end")
        result_start = augmenter.pad(sequences, target_length, mode="start")
        result_center = augmenter.pad(sequences, target_length, mode="center")
        
        # End mode: sequence at start, padding at end
        assert np.array_equal(result_end[:, :50], sequences)
        
        # Start mode: padding at start, sequence at end
        assert np.array_equal(result_start[:, -50:], sequences)
        
        # Center mode: padding on both sides
        start = (60 - 50) // 2
        assert np.array_equal(result_center[:, start:start+50], sequences)
    
    def test_pad_invalid_mode_raises(self, sequences, augmenter):
        """Invalid pad mode should raise error."""
        with pytest.raises(ValueError):
            augmenter.pad(sequences, target_length=100, mode="invalid")
    
    def test_pad_variable_length(self, augmenter):
        """Pad should handle variable length sequences."""
        sequences = [
            np.array([0, 1, 2, 3], dtype=np.uint8),
            np.array([0, 1], dtype=np.uint8),
            np.array([0, 1, 2, 3, 0, 1], dtype=np.uint8),
        ]
        
        result = augmenter.pad(sequences, target_length=10, pad_value=0)
        
        assert result.shape == (3, 10)
    
    def test_add_noise(self, sequences, augmenter):
        """Add noise should introduce random changes."""
        result = augmenter.add_noise(sequences, noise_rate=0.1)
        
        # Should have some differences
        n_diffs = np.sum(sequences != result)
        assert n_diffs > 0
    
    def test_augment_batch_default(self, sequences, augmenter):
        """Augment batch should apply default augmentations."""
        result = augmenter.augment_batch(sequences, p=0.5)
        
        assert result.shape == sequences.shape
    
    def test_augment_batch_specific(self, sequences, augmenter):
        """Augment batch should apply specified augmentations."""
        result = augmenter.augment_batch(
            sequences, 
            augmentations=["reverse_complement", "add_noise"],
            p=0.5
        )
        
        assert result.shape == sequences.shape
    
    def test_augment_batch_return_original(self, sequences, augmenter):
        """Augment batch with return_original should concatenate."""
        result = augmenter.augment_batch(sequences, return_original=True)
        
        assert result.shape == (200, 50)
        assert np.array_equal(result[:100], sequences)
    
    def test_augment_batch_unknown_augmentation_raises(self, sequences, augmenter):
        """Unknown augmentation should raise error."""
        with pytest.raises(ValueError, match="Unknown augmentation"):
            augmenter.augment_batch(sequences, augmentations=["unknown"])
    
    def test_create_augmented_dataset(self, sequences, augmenter):
        """Create augmented dataset should multiply data."""
        labels = np.random.randint(0, 2, size=len(sequences))
        
        aug_seqs, aug_labels = augmenter.create_augmented_dataset(
            sequences, labels, augmentation_factor=3
        )
        
        assert len(aug_seqs) == 300
        assert len(aug_labels) == 300


class TestConvenienceFunctions:
    """Tests for standalone augmentation functions."""
    
    @pytest.fixture
    def sequences(self):
        """Generate test sequences."""
        gen = DNAGenerator(seed=42)
        return gen.generate(n=10, length=20, encoding="index")
    
    def test_reverse_complement_function(self, sequences):
        """Standalone reverse complement should work."""
        result = reverse_complement(sequences)
        
        assert result.shape == sequences.shape
        
        # Double reverse complement should give original
        double_rc = reverse_complement(result)
        assert np.array_equal(double_rc, sequences)
    
    def test_one_hot_encode_shape(self, sequences):
        """One-hot encoding should add dimension."""
        result = one_hot_encode(sequences, n_classes=4)
        
        assert result.shape == (10, 20, 4)
    
    def test_one_hot_encode_values(self, sequences):
        """One-hot encoding should have correct values."""
        result = one_hot_encode(sequences, n_classes=4)
        
        # Each position should sum to 1
        assert np.allclose(result.sum(axis=2), 1.0)
        
        # Only one position should be 1
        assert np.all(result.max(axis=2) == 1.0)
    
    def test_one_hot_encode_protein(self):
        """One-hot encoding should work for proteins."""
        gen = DNAGenerator(seed=42)
        seq = gen.generate(n=5, length=10, encoding="index")
        
        # Use 20 classes for protein
        result = one_hot_encode(seq, n_classes=20)
        
        assert result.shape == (5, 10, 20)
    
    def test_index_encode_strings(self):
        """Index encode should convert strings to integers."""
        strings = ["ACGT", "GGCC", "TTAA"]
        result = index_encode(strings, alphabet="ACGT")
        
        assert result.shape == (3, 4)
        assert result.dtype == np.uint8
        
        # First sequence should be [0, 1, 2, 3]
        assert np.array_equal(result[0], [0, 1, 2, 3])
    
    def test_index_encode_lowercase(self):
        """Index encode should handle lowercase."""
        strings = ["acgt", "ACGT"]
        result = index_encode(strings, alphabet="ACGT")
        
        assert np.array_equal(result[0], result[1])
    
    def test_index_encode_variable_length(self):
        """Index encode should handle variable length with padding."""
        strings = ["AC", "ACGT", "A"]
        result = index_encode(strings, alphabet="ACGT")
        
        assert result.shape == (3, 4)  # Padded to max length
    
    def test_string_encode(self, sequences):
        """String encode should convert to strings."""
        result = string_encode(sequences, alphabet="ACGT")
        
        assert len(result) == 10
        assert all(len(s) == 20 for s in result)
        assert all(set(s).issubset(set("ACGT")) for s in result)
    
    def test_roundtrip_encoding(self, sequences):
        """Index -> String -> Index should give original."""
        strings = string_encode(sequences, alphabet="ACGT")
        recovered = index_encode(strings, alphabet="ACGT")
        
        assert np.array_equal(sequences, recovered)


class TestAugmentationResult:
    """Tests for AugmentationResult dataclass."""
    
    def test_augmentation_result_creation(self):
        """AugmentationResult should be created with sequences."""
        seqs = np.random.randint(0, 4, size=(10, 50), dtype=np.uint8)
        labels = np.random.randint(0, 2, size=10)
        
        result = AugmentationResult(
            sequences=seqs,
            labels=labels,
            metadata={"augmentation": "test"}
        )
        
        assert result.sequences.shape == (10, 50)
        assert result.labels.shape == (10,)
        assert result.metadata["augmentation"] == "test"
    
    def test_augmentation_result_optional_fields(self):
        """AugmentationResult optional fields should default to None."""
        seqs = np.random.randint(0, 4, size=(10, 50), dtype=np.uint8)
        
        result = AugmentationResult(sequences=seqs)
        
        assert result.labels is None
        assert result.metadata is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

