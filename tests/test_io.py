"""
Tests for BioForge I/O utilities.
"""

import numpy as np
import pytest
from pathlib import Path
from bioforge import DNAGenerator
from bioforge.io import (
    write_fasta, read_fasta, iter_fasta,
    write_fastq, read_fastq, iter_fastq,
    generate_quality_scores,
    to_numpy, to_hdf5, load_hdf5,
)


class TestFastaIO:
    """Tests for FASTA I/O."""
    
    @pytest.fixture
    def sequences(self):
        """Generate test sequences."""
        gen = DNAGenerator(seed=42)
        return gen.generate(n=10, length=50, encoding="index")
    
    def test_fasta_roundtrip_string(self, sequences, tmp_path):
        """FASTA should roundtrip string sequences."""
        gen = DNAGenerator(seed=42)
        strings = gen.generate(n=10, length=50, encoding="string")
        
        filepath = tmp_path / "test.fa"
        write_fasta(strings, filepath)
        loaded = read_fasta(filepath, encoding="string")
        
        assert strings == loaded
    
    def test_fasta_roundtrip_index(self, sequences, tmp_path):
        """FASTA should roundtrip index-encoded sequences."""
        filepath = tmp_path / "test.fa"
        write_fasta(sequences, filepath, sequence_type="dna")
        loaded = read_fasta(filepath, encoding="index", sequence_type="dna")
        
        assert np.array_equal(sequences, loaded)
    
    def test_fasta_with_ids(self, sequences, tmp_path):
        """FASTA should preserve custom IDs."""
        ids = [f"custom_id_{i}" for i in range(len(sequences))]
        
        filepath = tmp_path / "test.fa"
        write_fasta(sequences, filepath, ids=ids)
        loaded = read_fasta(filepath, encoding="dict")
        
        assert all(id in loaded for id in ids)
    
    def test_fasta_gzip(self, sequences, tmp_path):
        """FASTA should support gzip compression."""
        filepath = tmp_path / "test.fa.gz"
        write_fasta(sequences, filepath, compress=True)
        loaded = read_fasta(filepath, encoding="index")
        
        assert np.array_equal(sequences, loaded)
    
    def test_fasta_iterator(self, sequences, tmp_path):
        """iter_fasta should yield batches."""
        filepath = tmp_path / "test.fa"
        write_fasta(sequences, filepath)
        
        batches = list(iter_fasta(filepath, batch_size=3))
        
        # 10 sequences / 3 per batch = 4 batches (3+3+3+1)
        assert len(batches) == 4
        
        # First batch should have 3 sequences
        headers, seqs = batches[0]
        assert len(seqs) == 3


class TestFastqIO:
    """Tests for FASTQ I/O."""
    
    @pytest.fixture
    def sequences(self):
        """Generate test sequences."""
        gen = DNAGenerator(seed=42)
        return gen.generate(n=10, length=50, encoding="index")
    
    @pytest.fixture
    def quality_scores(self, sequences):
        """Generate test quality scores."""
        return generate_quality_scores(
            n_sequences=10,
            length=50,
            mean_quality=30,
            seed=42
        )
    
    def test_fastq_roundtrip_default_quality(self, sequences, tmp_path):
        """FASTQ should roundtrip with default quality."""
        filepath = tmp_path / "test.fq"
        write_fastq(sequences, filepath, default_quality=30)
        loaded = read_fastq(filepath, encoding="index")
        
        assert np.array_equal(sequences, loaded)
    
    def test_fastq_roundtrip_with_quality(self, sequences, quality_scores, tmp_path):
        """FASTQ should preserve quality scores."""
        filepath = tmp_path / "test.fq"
        write_fastq(sequences, filepath, quality_scores=quality_scores)
        
        loaded_seqs, loaded_quals = read_fastq(filepath, encoding="index", return_quality=True)
        
        assert np.array_equal(sequences, loaded_seqs)
        assert np.array_equal(quality_scores, loaded_quals)
    
    def test_fastq_string_format(self, sequences, tmp_path):
        """FASTQ should support string encoding."""
        filepath = tmp_path / "test.fq"
        write_fastq(sequences, filepath)
        loaded = read_fastq(filepath, encoding="string")
        
        assert len(loaded) == len(sequences)
        assert all(len(s) == 50 for s in loaded)
    
    def test_fastq_gzip(self, sequences, tmp_path):
        """FASTQ should support gzip compression."""
        filepath = tmp_path / "test.fq.gz"
        write_fastq(sequences, filepath, compress=True)
        loaded = read_fastq(filepath, encoding="index")
        
        assert np.array_equal(sequences, loaded)
    
    def test_fastq_with_ids(self, sequences, tmp_path):
        """FASTQ should preserve custom IDs."""
        ids = [f"read_{i}" for i in range(len(sequences))]
        
        filepath = tmp_path / "test.fq"
        write_fastq(sequences, filepath, ids=ids)
        loaded = read_fastq(filepath, encoding="dict")
        
        assert all(id in loaded for id in ids)
    
    def test_fastq_iterator(self, sequences, tmp_path):
        """iter_fastq should yield batches with quality."""
        filepath = tmp_path / "test.fq"
        write_fastq(sequences, filepath)
        
        batches = list(iter_fastq(filepath, batch_size=3, return_quality=True))
        
        assert len(batches) == 4
        
        # Each batch should have headers, seqs, and quality
        headers, seqs, quals = batches[0]
        assert len(seqs) == 3
        assert len(quals) == 3


class TestQualityScoreGeneration:
    """Tests for quality score generation."""
    
    def test_quality_score_shape(self):
        """Should generate correct shape."""
        quals = generate_quality_scores(100, 150, seed=42)
        
        assert quals.shape == (100, 150)
    
    def test_quality_score_range(self):
        """Quality should be in valid Phred range."""
        quals = generate_quality_scores(100, 150, seed=42)
        
        assert quals.min() >= 0
        assert quals.max() <= 42
    
    def test_quality_mean(self):
        """Mean quality should be approximately target."""
        quals = generate_quality_scores(
            1000, 100,
            mean_quality=35,
            std_quality=3,
            position_decay=0,
            seed=42
        )
        
        # Mean should be close to 35
        assert 33 < quals.mean() < 37
    
    def test_position_decay(self):
        """Quality should decrease toward 3' end."""
        quals = generate_quality_scores(
            1000, 200,
            mean_quality=35,
            position_decay=0.5,
            seed=42
        )
        
        # Mean quality at start should be higher than at end
        start_mean = quals[:, :20].mean()
        end_mean = quals[:, -20:].mean()
        
        assert start_mean > end_mean


class TestMLFormats:
    """Tests for ML format exports."""
    
    @pytest.fixture
    def sequences(self):
        """Generate test sequences."""
        gen = DNAGenerator(seed=42)
        return gen.generate(n=100, length=50, encoding="index")
    
    @pytest.fixture
    def labels(self):
        """Generate test labels."""
        return np.random.randint(0, 2, size=100)
    
    def test_numpy_roundtrip(self, sequences, labels, tmp_path):
        """NumPy format should roundtrip."""
        filepath = tmp_path / "test.npz"
        to_numpy(sequences, filepath, labels=labels)
        
        loaded = np.load(filepath)
        
        assert np.array_equal(loaded["sequences"], sequences)
        assert np.array_equal(loaded["labels"], labels)
    
    def test_numpy_compressed(self, sequences, tmp_path):
        """NumPy should support compression."""
        uncompressed = tmp_path / "uncompressed.npz"
        compressed = tmp_path / "compressed.npz"
        
        to_numpy(sequences, uncompressed, compressed=False)
        to_numpy(sequences, compressed, compressed=True)
        
        # Both should load correctly
        assert np.array_equal(
            np.load(uncompressed)["sequences"],
            np.load(compressed)["sequences"]
        )
    
    def test_hdf5_roundtrip(self, sequences, labels, tmp_path):
        """HDF5 format should roundtrip."""
        filepath = tmp_path / "test.h5"
        to_hdf5(sequences, filepath, labels=labels)
        
        loaded = load_hdf5(filepath)
        
        assert np.array_equal(loaded["sequences"], sequences)
        assert np.array_equal(loaded["labels"], labels)
    
    def test_hdf5_metadata(self, sequences, tmp_path):
        """HDF5 should store metadata."""
        metadata = {"description": "test dataset", "version": 1}
        
        filepath = tmp_path / "test.h5"
        to_hdf5(sequences, filepath, metadata=metadata)
        
        loaded = load_hdf5(filepath)
        
        assert loaded["meta_description"] == "test dataset"
        assert loaded["meta_version"] == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

