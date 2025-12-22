"""
Tests for BioForge generators.
"""

import numpy as np
import pytest
from bioforge import DNAGenerator, ProteinGenerator, RNAGenerator, CodonGenerator
from bioforge.models import JC69, K80, HKY85
from bioforge.generators.rna import RNAMetadata
from bioforge.generators.codon import (
    GENETIC_CODE, HUMAN_CODON_USAGE, ECOLI_CODON_USAGE,
    CodonMetadata, _codon_to_indices, _indices_to_codon,
)
from bioforge.generators.motif import (
    Motif, MotifInserter, MotifInstance, MotifInsertionResult,
    tata_box, kozak_sequence, polya_signal, sp1_site, nfkb_site,
    creb_site, e_box, cpg_island,
)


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
        gen = DNAGenerator(seed=42)
        ancestor = gen.generate(n=1, length=1000)[0]
        
        # Use a different seed for the model than the generator
        model = JC69(seed=123)
        descendant = model.evolve_sequence(ancestor, branch_length=0.1)
        
        # Should have some differences (branch length 0.1 = ~10% expected)
        differences = np.sum(ancestor != descendant)
        assert differences > 0
        # But not too many 
        assert differences < 300
    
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


class TestRNAGenerator:
    """Tests for RNA sequence generation."""
    
    def test_basic_generation(self):
        gen = RNAGenerator(seed=42)
        sequences = gen.generate(n=100, length=50)
        
        assert sequences.shape == (100, 50)
        assert sequences.min() >= 0
        assert sequences.max() <= 3
    
    def test_gc_content(self):
        gen = RNAGenerator(gc_content=0.7, seed=42)
        sequences = gen.generate(n=1000, length=500)
        
        gc_observed = np.mean((sequences == 1) | (sequences == 2))
        assert 0.65 < gc_observed < 0.75
    
    def test_onehot_encoding(self):
        gen = RNAGenerator(seed=42)
        onehot = gen.generate(n=10, length=50, encoding="onehot")
        
        assert onehot.shape == (10, 50, 4)
        assert onehot.dtype == np.float32
        assert np.allclose(onehot.sum(axis=2), 1.0)
    
    def test_string_encoding(self):
        gen = RNAGenerator(seed=42)
        strings = gen.generate(n=5, length=20, encoding="string")
        
        assert len(strings) == 5
        assert all(len(s) == 20 for s in strings)
        # RNA uses U instead of T
        assert all(set(s).issubset({'A', 'C', 'G', 'U'}) for s in strings)
    
    def test_reproducibility(self):
        gen1 = RNAGenerator(seed=42)
        gen2 = RNAGenerator(seed=42)
        
        seq1 = gen1.generate(n=100, length=50)
        seq2 = gen2.generate(n=100, length=50)
        
        assert np.array_equal(seq1, seq2)
    
    def test_metadata(self):
        gen = RNAGenerator(gc_content=0.6, seed=42)
        sequences, metadata = gen.generate(n=10, length=50, return_metadata=True)
        
        assert isinstance(metadata, RNAMetadata)
        assert metadata.length == 50
        assert metadata.gc_content == 0.6
        assert metadata.seed == 42
    
    def test_mutation(self):
        gen = RNAGenerator(seed=42)
        original = gen.generate(n=10, length=100)
        
        mutated, positions = gen.mutate(
            original, 
            mutation_rate=0.1, 
            return_positions=True
        )
        
        assert not np.array_equal(original, mutated)
        assert len(positions) == 10
    
    def test_from_dna_strings(self):
        gen = RNAGenerator(seed=42)
        dna_strings = ["ACGT", "TTAA", "GCGC"]
        
        rna_strings = gen.from_dna(dna_strings, encoding="string")
        
        assert rna_strings == ["ACGU", "UUAA", "GCGC"]
    
    def test_from_dna_index(self):
        gen = RNAGenerator(seed=42)
        dna = np.array([[0, 1, 2, 3], [3, 3, 0, 0]], dtype=np.uint8)
        
        rna = gen.from_dna(dna, encoding="index")
        
        assert np.array_equal(rna, dna)  # Same indices
    
    def test_to_dna_strings(self):
        gen = RNAGenerator(seed=42)
        rna_strings = ["ACGU", "UUAA"]
        
        dna_strings = gen.to_dna(rna_strings, encoding="string")
        
        assert dna_strings == ["ACGT", "TTAA"]
    
    def test_invalid_gc_raises(self):
        with pytest.raises(ValueError):
            RNAGenerator(gc_content=1.5)
    
    def test_invalid_encoding_raises(self):
        gen = RNAGenerator(seed=42)
        with pytest.raises(ValueError):
            gen.generate(n=10, length=50, encoding="invalid")


class TestCodonGenerator:
    """Tests for codon-aware sequence generation."""
    
    def test_basic_generation(self):
        gen = CodonGenerator(seed=42)
        sequences = gen.generate(n=100, n_codons=50)
        
        # Should be n_codons + start + stop = 52 codons * 3 = 156 bp
        assert sequences.shape == (100, 156)
    
    def test_generation_no_start_stop(self):
        gen = CodonGenerator(seed=42)
        sequences = gen.generate(n=10, n_codons=50, add_start=False, add_stop=False)
        
        # 50 codons * 3 = 150 bp
        assert sequences.shape == (10, 150)
    
    def test_generation_string_encoding(self):
        gen = CodonGenerator(seed=42)
        sequences = gen.generate(n=5, n_codons=10, encoding="string")
        
        assert len(sequences) == 5
        assert all(isinstance(s, str) for s in sequences)
        assert all(len(s) == 36 for s in sequences)  # 12 codons * 3
    
    def test_metadata(self):
        gen = CodonGenerator(organism="human", seed=42)
        sequences, metadata = gen.generate(
            n=10, n_codons=50, return_metadata=True
        )
        
        assert isinstance(metadata, CodonMetadata)
        assert metadata.n_codons == 52  # 50 + start + stop
        assert metadata.has_start_codon
        assert metadata.has_stop_codon
        assert metadata.organism == "human"
    
    def test_human_codon_usage(self):
        gen = CodonGenerator(organism="human", seed=42)
        sequences = gen.generate(n=100, n_codons=100, add_start=False, add_stop=False)
        
        # Just verify it generates valid sequences
        assert sequences.shape == (100, 300)
    
    def test_ecoli_codon_usage(self):
        gen = CodonGenerator(organism="ecoli", seed=42)
        sequences = gen.generate(n=50, n_codons=50)
        
        assert sequences.shape[0] == 50
    
    def test_custom_codon_usage(self):
        # Custom equal usage for all codons
        custom = {codon: 1.0 for codon in GENETIC_CODE.keys()}
        gen = CodonGenerator(codon_usage=custom, seed=42)
        sequences = gen.generate(n=10, n_codons=50)
        
        assert sequences.shape[0] == 10
    
    def test_from_protein_single(self):
        gen = CodonGenerator(seed=42)
        protein = "MVLSPADKTN"
        
        cds = gen.from_protein(protein, add_stop=False)
        
        # 10 amino acids * 3 = 30 bp
        assert len(cds) == 30
        assert cds.dtype == np.uint8
    
    def test_from_protein_with_stop(self):
        gen = CodonGenerator(seed=42)
        protein = "MTEST"
        
        cds = gen.from_protein(protein, add_stop=True)
        
        # 5 amino acids + stop = 6 codons = 18 bp
        assert len(cds) == 18
    
    def test_from_protein_string_encoding(self):
        gen = CodonGenerator(seed=42)
        protein = "MTEST"
        
        cds = gen.from_protein(protein, add_stop=False, encoding="string")
        
        assert isinstance(cds, str)
        assert len(cds) == 15
        assert cds.startswith("ATG")  # Starts with M -> ATG
    
    def test_from_protein_list(self):
        gen = CodonGenerator(seed=42)
        proteins = ["MVLS", "MTEST"]
        
        cds_list = gen.from_protein(proteins, add_stop=False)
        
        assert len(cds_list) == 2
    
    def test_translate(self):
        gen = CodonGenerator(seed=42)
        cds = gen.generate(n=1, n_codons=50, encoding="string")[0]
        
        protein = gen.translate(cds)
        
        assert isinstance(protein, str)
        assert protein.startswith("M")  # Start codon
        assert protein.endswith("*")  # Stop codon
    
    def test_translate_array(self):
        gen = CodonGenerator(seed=42)
        cds = gen.generate(n=5, n_codons=20)
        
        proteins = gen.translate(cds)
        
        assert len(proteins) == 5
        assert all(p.startswith("M") for p in proteins)
    
    def test_is_valid_cds(self):
        gen = CodonGenerator(seed=42)
        
        # Valid CDS
        cds = gen.generate(n=1, n_codons=50, encoding="string")[0]
        assert gen.is_valid_cds(cds)
        
        # Invalid: wrong length
        assert not gen.is_valid_cds("ATGAA")  # Not divisible by 3
        
        # Invalid: no start codon
        assert not gen.is_valid_cds("GCATAA", require_start=True)
    
    def test_get_gc_content(self):
        gen = CodonGenerator(seed=42)
        sequences = gen.generate(n=100, n_codons=50)
        
        gc = gen.get_gc_content(sequences)
        
        assert 0.3 < gc < 0.7  # Reasonable GC range
    
    def test_codon_helper_functions(self):
        # Test _codon_to_indices
        indices = _codon_to_indices("ATG")
        assert np.array_equal(indices, [0, 3, 2])
        
        # Test _indices_to_codon
        codon = _indices_to_codon(np.array([0, 3, 2]))
        assert codon == "ATG"


class TestMotif:
    """Tests for Motif class."""
    
    def test_from_consensus_basic(self):
        motif = Motif.from_consensus("TATAAA", name="TATA", seed=42)
        
        assert motif.length == 6
        assert motif.name == "TATA"
        assert motif.consensus == "TATAAA"
    
    def test_from_consensus_iupac(self):
        motif = Motif.from_consensus("CANNTG", name="E_box", seed=42)
        
        assert motif.length == 6
        # N positions should have equal probability for all bases
        assert np.allclose(motif.pwm[2], [0.25, 0.25, 0.25, 0.25], atol=0.01)
    
    def test_from_pwm(self):
        pwm = np.array([
            [0.8, 0.1, 0.05, 0.05],
            [0.1, 0.8, 0.05, 0.05],
        ])
        motif = Motif.from_pwm(pwm, name="test", seed=42)
        
        assert motif.length == 2
        assert np.allclose(motif.pwm.sum(axis=1), 1.0)
    
    def test_from_instances(self):
        instances = ["ACGT", "ACGT", "ACGT", "GCGT"]
        motif = Motif.from_instances(instances, name="test", seed=42)
        
        assert motif.length == 4
        # First position should favor A
        assert motif.pwm[0, 0] > motif.pwm[0, 2]
    
    def test_sample(self):
        motif = Motif.from_consensus("TATAAA", seed=42)
        instances = motif.sample(n=100)
        
        assert instances.shape == (100, 6)
        assert instances.dtype == np.uint8
    
    def test_sample_string(self):
        motif = Motif.from_consensus("TATAAA", seed=42)
        instances = motif.sample_string(n=5)
        
        assert len(instances) == 5
        assert all(isinstance(s, str) for s in instances)
        assert all(len(s) == 6 for s in instances)
    
    def test_reverse_complement(self):
        motif = Motif.from_consensus("ACGT", seed=42)
        rc = motif.reverse_complement()
        
        assert rc.length == 4
        assert rc.consensus == "ACGT"  # ACGT is palindrome
    
    def test_reverse_complement_asymmetric(self):
        motif = Motif.from_consensus("AAAA", seed=42)
        rc = motif.reverse_complement()
        
        assert rc.consensus == "TTTT"
    
    def test_score(self):
        motif = Motif.from_consensus("TATAAA", seed=42)
        
        # Perfect match should have high score
        perfect = np.array([3, 0, 3, 0, 0, 0], dtype=np.uint8)  # TATAAA
        score_perfect = motif.score(perfect)
        
        # Mismatch should have lower score
        mismatch = np.array([0, 0, 0, 0, 0, 0], dtype=np.uint8)  # AAAAAA
        score_mismatch = motif.score(mismatch)
        
        assert score_perfect > score_mismatch
    
    def test_score_wrong_length_raises(self):
        motif = Motif.from_consensus("TATAAA", seed=42)
        
        with pytest.raises(ValueError):
            motif.score(np.array([0, 1, 2], dtype=np.uint8))


class TestMotifInserter:
    """Tests for MotifInserter class."""
    
    @pytest.fixture
    def sequences(self):
        gen = DNAGenerator(seed=42)
        return gen.generate(n=100, length=200)
    
    @pytest.fixture
    def inserter(self):
        return MotifInserter(seed=42)
    
    def test_add_motif(self, inserter):
        motif = Motif.from_consensus("TATAAA", seed=42)
        inserter.add_motif(motif, frequency=0.5)
        
        assert len(inserter._motifs) == 1
    
    def test_add_motif_chaining(self, inserter):
        motif1 = Motif.from_consensus("TATAAA", seed=42)
        motif2 = Motif.from_consensus("GGGCGG", seed=43)
        
        result = inserter.add_motif(motif1).add_motif(motif2)
        
        assert result is inserter
        assert len(inserter._motifs) == 2
    
    def test_clear_motifs(self, inserter):
        motif = Motif.from_consensus("TATAAA", seed=42)
        inserter.add_motif(motif)
        inserter.clear_motifs()
        
        assert len(inserter._motifs) == 0
    
    def test_insert_basic(self, sequences, inserter):
        motif = Motif.from_consensus("TATAAA", seed=42)
        inserter.add_motif(motif, frequency=0.5)
        
        result = inserter.insert(sequences)
        
        assert isinstance(result, MotifInsertionResult)
        assert result.sequences.shape == sequences.shape
        assert len(result.labels) == 100
        assert len(result.positions) == 100
    
    def test_insert_frequency(self, sequences, inserter):
        motif = Motif.from_consensus("TATAAA", seed=42)
        inserter.add_motif(motif, frequency=0.3)
        
        result = inserter.insert(sequences)
        
        # About 30% should have motifs
        assert 20 < result.n_positive < 40
    
    def test_insert_position_center(self, sequences, inserter):
        motif = Motif.from_consensus("TATAAA", seed=42)
        inserter.add_motif(motif, frequency=1.0)
        
        result = inserter.insert(sequences, position="center")
        
        # All positions should be near center
        for pos_list in result.positions:
            if pos_list:
                pos = pos_list[0].position
                assert 95 <= pos <= 100  # Center of 200bp
    
    def test_insert_no_motifs_raises(self, sequences, inserter):
        with pytest.raises(ValueError, match="No motifs added"):
            inserter.insert(sequences)
    
    def test_insert_multiple(self, sequences, inserter):
        motif = Motif.from_consensus("GGGCGG", seed=42)
        inserter.add_motif(motif)
        
        result = inserter.insert_multiple(sequences, n_instances=(1, 3))
        
        assert result.sequences.shape == sequences.shape
        # Should have varying numbers of motifs
        counts = [len(pos) for pos in result.positions]
        assert max(counts) >= 1
    
    def test_insert_multiple_spacing(self, sequences, inserter):
        motif = Motif.from_consensus("TATAAA", seed=42)
        inserter.add_motif(motif)
        
        result = inserter.insert_multiple(
            sequences, 
            n_instances=3, 
            min_spacing=30
        )
        
        # Check spacing between motifs
        for pos_list in result.positions:
            if len(pos_list) > 1:
                positions = sorted([p.position for p in pos_list])
                for i in range(len(positions) - 1):
                    assert positions[i+1] - positions[i] >= 30


class TestPredefinedMotifs:
    """Tests for pre-defined biological motifs."""
    
    def test_tata_box(self):
        motif = tata_box(seed=42)
        assert motif.name == "TATA_box"
        assert motif.length == 7
    
    def test_kozak_sequence(self):
        motif = kozak_sequence(seed=42)
        assert motif.name == "Kozak"
        assert "ATG" in motif.consensus
    
    def test_polya_signal(self):
        motif = polya_signal(seed=42)
        assert motif.name == "polyA_signal"
        assert motif.consensus == "AATAAA"
    
    def test_sp1_site(self):
        motif = sp1_site(seed=42)
        assert motif.name == "Sp1"
        assert motif.length == 6
    
    def test_nfkb_site(self):
        motif = nfkb_site(seed=42)
        assert motif.name == "NFkB"
        assert motif.length == 10
    
    def test_creb_site(self):
        motif = creb_site(seed=42)
        assert motif.name == "CREB"
        assert motif.consensus == "TGACGTCA"
    
    def test_e_box(self):
        motif = e_box(seed=42)
        assert motif.name == "E_box"
        assert motif.length == 6
    
    def test_cpg_island(self):
        motif = cpg_island(length=30, seed=42)
        assert motif.name == "CpG_island"
        assert motif.length == 30
        # Should have high GC probability
        assert motif.pwm[0, 1] + motif.pwm[0, 2] > 0.5


class TestMotifInsertionResult:
    """Tests for MotifInsertionResult."""
    
    def test_n_sequences(self):
        sequences = np.zeros((50, 100), dtype=np.uint8)
        labels = np.array([1] * 25 + [0] * 25, dtype=np.int32)
        positions = [[] for _ in range(50)]
        
        result = MotifInsertionResult(
            sequences=sequences,
            labels=labels,
            positions=positions
        )
        
        assert result.n_sequences == 50
    
    def test_n_positive_negative(self):
        sequences = np.zeros((100, 50), dtype=np.uint8)
        labels = np.array([1] * 30 + [0] * 70, dtype=np.int32)
        positions = [[] for _ in range(100)]
        
        result = MotifInsertionResult(
            sequences=sequences,
            labels=labels,
            positions=positions
        )
        
        assert result.n_positive == 30
        assert result.n_negative == 70


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
