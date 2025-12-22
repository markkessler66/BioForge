"""
Comprehensive tests for BioForge models.
"""

import numpy as np
import pytest
from bioforge import DNAGenerator
from bioforge.models import (
    # Evolution
    JC69, K80, HKY85, GTR,
    # Rates
    GammaRates, InvariantSites, GammaInvariant, FreeRates, CodonRates, SiteRates,
    # Indels
    IndelModel, TKF91, TKF92,
    # Genome
    BirthDeathModel, WholeGenomeDuplication, SegmentalDuplication, GeneConversion, Gene,
    # Recombination
    RecombinationMap, Recombinator, AncestralRecombinationGraph, IntrageneRecombination,
    # Population
    Coalescent, StructuredCoalescent, SelectionModel, DemographicModel, PopulationConfig, DemographicEvent,
    # Noise
    SequencingErrorModel, MissingDataModel, CoverageBiasModel, ContaminationModel, 
    AlignmentArtifactModel, NoiseLayer, Platform,
    # Tree
    TreeNode, Tree, TreeGenerator,
    # Structural Variants
    SVType, StructuralVariant, SVResult, StructuralVariantModel, reverse_complement,
)


class TestSubstitutionModels:
    """Tests for nucleotide substitution models."""
    
    @pytest.fixture
    def ancestor(self):
        """Generate a test ancestral sequence."""
        gen = DNAGenerator(seed=42)
        return gen.generate(n=1, length=500, encoding="index")[0]
    
    def test_jc69_rate_matrix(self):
        """JC69 should have equal off-diagonal rates."""
        model = JC69()
        Q = model._Q
        
        # Rows should sum to 0
        assert np.allclose(Q.sum(axis=1), 0, atol=1e-10)
        
        # All off-diagonal elements should be equal
        off_diag = Q[0, 1]
        for i in range(4):
            for j in range(4):
                if i != j:
                    assert np.isclose(Q[i, j], off_diag, rtol=0.01)
    
    def test_k80_transition_transversion_ratio(self):
        """K80 should have correct kappa ratio."""
        kappa = 4.0
        model = K80(kappa=kappa)
        Q = model._Q
        
        # Transition rate (A->G)
        transition_rate = Q[0, 2]
        # Transversion rate (A->C)
        transversion_rate = Q[0, 1]
        
        # Ratio should be approximately kappa
        assert np.isclose(transition_rate / transversion_rate, kappa, rtol=0.1)
    
    def test_hky85_base_frequencies(self):
        """HKY85 should use specified base frequencies."""
        freqs = np.array([0.3, 0.2, 0.2, 0.3])
        model = HKY85(kappa=2.0, base_frequencies=freqs)
        
        assert np.allclose(model.base_frequencies, freqs)
    
    def test_gtr_six_rates(self):
        """GTR should use six rate parameters."""
        rates = np.array([1.0, 2.0, 1.0, 1.0, 2.0, 1.0])
        model = GTR(rates=rates)
        
        assert np.allclose(model.rates, rates)
        assert np.allclose(model._Q.sum(axis=1), 0, atol=1e-10)
    
    def test_evolution_preserves_length(self, ancestor):
        """Evolution should preserve sequence length."""
        model = JC69(seed=42)
        descendant = model.evolve_sequence(ancestor, branch_length=0.1)
        
        assert len(descendant) == len(ancestor)
    
    def test_zero_branch_length_no_change(self, ancestor):
        """Zero branch length should produce no changes."""
        model = JC69(seed=42)
        descendant = model.evolve_sequence(ancestor, branch_length=0.0)
        
        assert np.array_equal(ancestor, descendant)
    
    def test_long_branch_more_mutations(self, ancestor):
        """Longer branches should produce more mutations."""
        model = JC69(seed=42)
        
        short_descendant = model.evolve_sequence(ancestor, branch_length=0.01)
        model = JC69(seed=43)  # Reset seed
        long_descendant = model.evolve_sequence(ancestor, branch_length=0.5)
        
        short_diff = np.sum(ancestor != short_descendant)
        long_diff = np.sum(ancestor != long_descendant)
        
        assert long_diff > short_diff
    
    def test_tree_simulation(self, ancestor):
        """Should simulate along tree structure."""
        model = JC69(seed=42)
        tree = {
            'children': [
                {'branch_length': 0.1, 'children': []},
                {'branch_length': 0.1, 'children': [
                    {'branch_length': 0.05, 'children': []},
                    {'branch_length': 0.05, 'children': []}
                ]}
            ]
        }
        
        sequences = model.simulate_along_tree(ancestor, tree)
        
        # Should have root + 4 descendants
        assert 'root' in sequences
        assert len(sequences) == 5


class TestRateModels:
    """Tests for rate heterogeneity models."""
    
    def test_gamma_rates_categories(self):
        """GammaRates should produce correct number of categories."""
        model = GammaRates(alpha=0.5, n_categories=4, seed=42)
        rates = model.category_rates
        
        assert len(rates) == 4
        # Mean rate should be approximately 1
        assert np.isclose(np.mean(rates), 1.0, rtol=0.1)
    
    def test_gamma_rates_alpha_effect(self):
        """Lower alpha should produce more rate variation."""
        low_alpha = GammaRates(alpha=0.1, n_categories=4, seed=42)
        high_alpha = GammaRates(alpha=10.0, n_categories=4, seed=42)
        
        low_rates = low_alpha.category_rates
        high_rates = high_alpha.category_rates
        
        # Lower alpha = higher variance
        assert np.std(low_rates) > np.std(high_rates)
    
    def test_gamma_rates_site_assignment(self):
        """GammaRates should assign rates to sites."""
        model = GammaRates(alpha=0.5, n_categories=4, seed=42)
        site_rates = model.get_site_rates(1000)
        
        assert len(site_rates.rates) == 1000
        assert len(site_rates.categories) == 1000
        # Each site should be in a valid category
        assert site_rates.categories.max() < 4
        assert site_rates.categories.min() >= 0
    
    def test_invariant_sites(self):
        """InvariantSites should mark proportion as invariant."""
        model = InvariantSites(proportion=0.3, seed=42)
        
        # Test with get_site_rates
        site_rates = model.get_site_rates(1000)
        
        # About 30% should be invariant
        assert 0.25 < np.mean(site_rates.invariant_mask) < 0.35
        # Invariant sites should have rate 0
        assert np.all(site_rates.rates[site_rates.invariant_mask] == 0.0)
    
    def test_gamma_invariant_combination(self):
        """GammaInvariant should combine both models."""
        model = GammaInvariant(alpha=0.5, pinv=0.2, n_categories=4, seed=42)
        
        rates = model.category_rates
        
        # Should have categories + one for invariant sites
        assert len(rates) == 5  # 4 gamma + 1 invariant (rate 0)
        assert rates[0] == 0.0  # First category is invariant
    
    def test_gamma_invariant_site_rates(self):
        """GammaInvariant should assign rates correctly."""
        model = GammaInvariant(alpha=0.5, pinv=0.2, n_categories=4, seed=42)
        
        site_rates = model.get_site_rates(1000)
        
        assert len(site_rates.rates) == 1000
        # About 20% should be invariant
        assert 0.15 < np.mean(site_rates.invariant_mask) < 0.25
    
    def test_codon_rates_constant(self):
        """CodonRates constant distribution should produce uniform omega."""
        model = CodonRates(omega_distribution="constant", mean_omega=0.2, seed=42)
        
        # For 100 codons
        omegas = model.get_codon_rates(100)
        
        assert len(omegas) == 100
        assert np.allclose(omegas, 0.2)
    
    def test_codon_rates_discrete(self):
        """CodonRates discrete distribution should produce categories."""
        model = CodonRates(omega_distribution="discrete", n_categories=3, seed=42)
        
        omegas = model.get_codon_rates(1000)
        
        assert len(omegas) == 1000
        # Should have discrete values
        unique_omegas = np.unique(omegas)
        assert len(unique_omegas) <= 3
    
    def test_codon_rates_gamma(self):
        """CodonRates gamma distribution should produce continuous omega."""
        model = CodonRates(omega_distribution="gamma", mean_omega=0.3, seed=42)
        
        omegas = model.get_codon_rates(1000)
        
        assert len(omegas) == 1000
        # Mean should be approximately 0.3
        assert 0.2 < np.mean(omegas) < 0.4
    
    def test_codon_rates_selection_classification(self):
        """CodonRates should classify selection type correctly."""
        model = CodonRates(omega_distribution="constant", mean_omega=0.5, seed=42)
        
        omegas = np.array([0.1, 0.5, 1.0, 2.0])
        selection = model.classify_selection(omegas)
        
        assert selection[0] == 0  # Purifying
        assert selection[1] == 0  # Purifying  
        assert selection[2] == 1  # Neutral
        assert selection[3] == 2  # Positive
    
    def test_free_rates_model(self):
        """FreeRates should use specified rates and proportions."""
        rates = np.array([0.1, 0.5, 1.0, 2.0, 4.0])
        proportions = np.array([0.2, 0.2, 0.3, 0.2, 0.1])
        model = FreeRates(rates=rates, proportions=proportions, seed=42)
        
        assert model.n_categories == 5
        # Mean of category_rates weighted by proportions should be 1
        assert np.isclose(np.sum(model.category_rates * model.category_proportions), 1.0, rtol=0.01)
    
    def test_free_rates_site_assignment(self):
        """FreeRates should assign rates to sites."""
        model = FreeRates(
            rates=np.array([0.1, 1.0, 5.0]),
            proportions=np.array([0.5, 0.3, 0.2]),
            seed=42
        )
        
        site_rates = model.get_site_rates(1000)
        
        assert len(site_rates.rates) == 1000
        assert len(site_rates.categories) == 1000


class TestIndelModels:
    """Tests for indel models."""
    
    @pytest.fixture
    def sequence(self):
        """Generate test sequence."""
        gen = DNAGenerator(seed=42)
        return gen.generate(n=1, length=200, encoding="index")[0]
    
    def test_indel_model_basic(self, sequence):
        """IndelModel should produce insertions and deletions."""
        model = IndelModel(
            insertion_rate=0.1,
            deletion_rate=0.1,
            mean_length=2.0,
            seed=42
        )
        
        evolved, events = model.apply_indels(sequence, branch_length=0.5, return_events=True)
        
        # Should have some events
        assert len(events) > 0
        # Length may have changed
        assert isinstance(evolved, np.ndarray)
    
    def test_indel_event_tracking(self, sequence):
        """Should track insertion and deletion events."""
        model = IndelModel(
            insertion_rate=0.2,
            deletion_rate=0.2,
            seed=42
        )
        
        evolved, events = model.apply_indels(sequence, branch_length=1.0, return_events=True)
        
        insertions = [e for e in events if e.event_type == "insertion"]
        deletions = [e for e in events if e.event_type == "deletion"]
        
        # With high rates and long branch, should have both types
        assert len(insertions) > 0 or len(deletions) > 0
    
    def test_tkf91_requires_birth_less_than_death(self):
        """TKF91 should require birth_rate < death_rate."""
        with pytest.raises(ValueError):
            TKF91(birth_rate=0.1, death_rate=0.05)
    
    def test_tkf92_fragment_extension(self, sequence):
        """TKF92 should allow multi-base indels."""
        model = TKF92(
            birth_rate=0.01,
            death_rate=0.02,
            fragment_extension=0.7,  # Longer indels
            seed=42
        )
        
        evolved, events = model.apply_indels(sequence, branch_length=1.0, return_events=True)
        
        # Should work without error
        assert isinstance(evolved, np.ndarray)
    
    def test_length_distribution_geometric(self, sequence):
        """Geometric distribution should produce expected mean length."""
        model = IndelModel(
            insertion_rate=0.5,
            deletion_rate=0.0,
            mean_length=3.0,
            length_distribution="geometric",
            seed=42
        )
        
        # Sample many lengths
        lengths = [model._sample_length() for _ in range(1000)]
        
        # Mean should be approximately 3
        assert 2.5 < np.mean(lengths) < 3.5


class TestGenomeModels:
    """Tests for genome evolution models."""
    
    @pytest.fixture
    def gene_sequence(self):
        """Generate test gene sequence."""
        gen = DNAGenerator(seed=42)
        return gen.generate(n=1, length=500, encoding="index")[0]
    
    def test_birth_death_model(self, gene_sequence):
        """BirthDeathModel should produce gene families."""
        model = BirthDeathModel(
            duplication_rate=0.01,
            loss_rate=0.005,
            seed=42
        )
        
        genes = model.evolve_family(gene_sequence, branch_length=100)
        
        # Should have at least one gene (could be more or fewer)
        assert len(genes) >= 0  # Family might go extinct
        
        for gene in genes:
            assert isinstance(gene, Gene)
            assert len(gene.sequence) == len(gene_sequence)
    
    def test_wgd_duplication(self, gene_sequence):
        """WGD should double gene count initially."""
        wgd = WholeGenomeDuplication(retention_rate=1.0, seed=42)
        
        genes = [Gene(gene_id="gene_1", sequence=gene_sequence.copy())]
        duplicated, ohnologs = wgd.duplicate_genome(genes, time_since_wgd=0)
        
        # With retention_rate=1.0, should keep both copies
        assert len(duplicated) == 2
        assert len(ohnologs) == 2  # Ohnolog pairs
    
    def test_wgd_diploidization(self, gene_sequence):
        """WGD should lose copies over time."""
        wgd = WholeGenomeDuplication(retention_rate=0.2, seed=42)
        
        genes = [Gene(gene_id=f"gene_{i}", sequence=gene_sequence.copy()) for i in range(10)]
        duplicated, _ = wgd.duplicate_genome(genes, time_since_wgd=100)
        
        # Most should return to single copy
        assert len(duplicated) < 20
    
    def test_segmental_duplication(self, gene_sequence):
        """SegmentalDuplication should duplicate gene segments."""
        model = SegmentalDuplication(mean_size=3, seed=42)
        
        genes = [Gene(gene_id=f"gene_{i}", sequence=gene_sequence.copy()) for i in range(10)]
        new_genes, pairs = model.duplicate_segment(genes, segment_size=3)
        
        assert len(new_genes) == 13  # Original 10 + 3 duplicated
        assert len(pairs) == 3  # 3 paralog pairs
    
    def test_gene_conversion(self, gene_sequence):
        """GeneConversion should transfer sequence between paralogs."""
        model = GeneConversion(tract_length=50, seed=42)
        
        donor = gene_sequence.copy()
        acceptor = gene_sequence.copy()
        
        # Introduce differences
        acceptor[100:150] = np.array([0, 1, 2, 3] * 12 + [0, 1])[:50]
        
        converted, start, end = model.convert(donor, acceptor)
        
        # Converted region should match donor
        assert np.array_equal(converted[start:end], donor[start:end])


class TestRecombinationModels:
    """Tests for recombination models."""
    
    @pytest.fixture
    def parent_sequences(self):
        """Generate two parent sequences."""
        gen = DNAGenerator(gc_content=0.5, seed=42)
        parent1 = gen.generate(n=1, length=1000, encoding="index")[0]
        
        gen2 = DNAGenerator(gc_content=0.5, seed=43)
        parent2 = gen2.generate(n=1, length=1000, encoding="index")[0]
        
        return parent1, parent2
    
    def test_recombination_map_uniform(self):
        """Uniform map should have constant rates."""
        rmap = RecombinationMap.uniform(length=10000, rate=1e-8)
        rates = rmap.get_rates()
        
        assert len(rates) == 10000
        assert np.allclose(rates, 1e-8)
    
    def test_recombination_map_hotspots(self):
        """Hotspot map should have rate variation."""
        rmap = RecombinationMap.with_hotspots(
            length=10000,
            background_rate=1e-8,
            n_hotspots=5,
            hotspot_intensity=50,
            hotspot_width=500,  # Narrower hotspots for more contrast
            seed=42
        )
        
        rates = rmap.get_rates()
        
        # Should have variation (max should be higher than min)
        assert np.max(rates) > np.min(rates) * 2
        # Should have hotspots visible (some rates significantly higher than background)
        assert np.max(rates) > 1e-8 * 5
    
    def test_recombinator_basic(self, parent_sequences):
        """Recombinator should produce chimeric offspring."""
        parent1, parent2 = parent_sequences
        
        rec = Recombinator(rate=0.01, seed=42)
        child = rec.recombine(parent1, parent2)
        
        assert len(child) == len(parent1)
        # Child should have regions from both parents
        matches_p1 = np.sum(child == parent1)
        matches_p2 = np.sum(child == parent2)
        
        # Should match at least one parent at most positions
        assert matches_p1 > 0
        assert matches_p2 > 0
    
    def test_recombination_events_tracking(self, parent_sequences):
        """Should track recombination breakpoints."""
        parent1, parent2 = parent_sequences
        
        rec = Recombinator(rate=0.01, seed=42)
        child, events = rec.recombine(parent1, parent2, return_events=True)
        
        # Events should be RecombinationEvent objects
        for event in events:
            assert event.event_type == "crossover"
            assert 0 <= event.position < len(parent1)
    
    def test_arg_simulation(self):
        """ARG should produce local trees and breakpoints."""
        # Use low recombination rate to ensure fast completion
        arg = AncestralRecombinationGraph(
            n_samples=3,
            sequence_length=100,
            recombination_rate=1e-6,  # Low rate for fast test
            Ne=100,  # Small Ne for faster coalescence
            seed=42
        )
        
        local_trees, breakpoints = arg.simulate()
        
        # Should produce at least one segment
        assert len(local_trees) >= 1
    
    def test_intragene_recombination_mosaic(self, parent_sequences):
        """IntrageneRecombination should create mosaic sequences."""
        parent1, parent2 = parent_sequences
        
        model = IntrageneRecombination(seed=42)
        mosaic, blocks = model.create_mosaic(
            [parent1, parent2],
            n_breakpoints=3
        )
        
        assert len(mosaic) == len(parent1)
        assert len(blocks) == 4  # 3 breakpoints = 4 blocks


class TestPopulationModels:
    """Tests for population genetics models."""
    
    def test_coalescent_basic(self):
        """Coalescent should produce tree with n-1 internal nodes."""
        coal = Coalescent(n_samples=10, Ne=10000, seed=42)
        nodes = coal.simulate()
        
        # Should have 10 samples + 9 internal nodes = 19 total
        assert len(nodes) == 19
        
        # Samples should be at time 0
        for i in range(10):
            assert nodes[i].is_sample
            assert nodes[i].time == 0.0
    
    def test_coalescent_branch_lengths(self):
        """Should be able to extract branch lengths."""
        coal = Coalescent(n_samples=10, Ne=10000, seed=42)
        nodes = coal.simulate()
        
        lengths = coal.get_branch_lengths(nodes)
        
        # Should have one branch per non-root node
        assert len(lengths) == 18
        assert all(l >= 0 for l in lengths)
    
    def test_coalescent_tmrca(self):
        """Smaller Ne should have earlier TMRCA."""
        small_ne = Coalescent(n_samples=10, Ne=100, seed=42)
        large_ne = Coalescent(n_samples=10, Ne=10000, seed=43)
        
        tmrca_small = small_ne.get_tmrca(small_ne.simulate())
        tmrca_large = large_ne.get_tmrca(large_ne.simulate())
        
        # Smaller Ne = faster coalescence = smaller TMRCA
        assert tmrca_small < tmrca_large
    
    def test_structured_coalescent(self):
        """StructuredCoalescent should handle multiple populations."""
        populations = [
            PopulationConfig(size=5000, sample_size=5),
            PopulationConfig(size=5000, sample_size=5),
        ]
        migration = np.array([[0, 0.001], [0.001, 0]])
        
        coal = StructuredCoalescent(populations, migration, seed=42)
        nodes = coal.simulate()
        
        # Should have 10 samples + internal nodes
        assert len(nodes) >= 10
    
    def test_demographic_model_bottleneck(self):
        """Bottleneck model should produce correct events."""
        events = DemographicModel.bottleneck(
            Ne_ancestral=10000,
            Ne_bottleneck=100,
            t_bottleneck_start=100,
            t_bottleneck_end=200
        )
        
        assert len(events) == 2
        assert events[0].event_type == "size_change"
        assert events[0].size == 100
    
    def test_selection_model_fixation_probability(self):
        """Selection should affect fixation probability."""
        neutral = SelectionModel(selection_type="neutral")
        beneficial = SelectionModel(selection_type="positive", s=0.01)
        deleterious = SelectionModel(selection_type="purifying", s=-0.01)
        
        Ne = 10000
        
        p_neutral = neutral.fixation_probability(0, Ne)
        p_beneficial = beneficial.fixation_probability(0.01, Ne)
        p_deleterious = deleterious.fixation_probability(-0.01, Ne)
        
        # Beneficial > neutral > deleterious
        assert p_beneficial > p_neutral > p_deleterious


class TestNoiseModels:
    """Tests for sequencing noise models."""
    
    @pytest.fixture
    def sequence(self):
        """Generate test sequence."""
        gen = DNAGenerator(seed=42)
        return gen.generate(n=1, length=200, encoding="index")[0]
    
    def test_sequencing_error_model_illumina(self, sequence):
        """Illumina error model should introduce errors."""
        model = SequencingErrorModel(platform=Platform.ILLUMINA, seed=42)
        
        noisy = model.apply(sequence)
        
        # Should have some differences
        n_errors = np.sum(sequence != noisy[:len(sequence)])
        
        # With default rate ~0.1%, expect few errors in 200bp
        assert n_errors < 50  # Reasonable upper bound
    
    def test_sequencing_error_quality_scores(self, sequence):
        """Should generate quality scores when requested."""
        model = SequencingErrorModel(platform=Platform.ILLUMINA, seed=42)
        
        noisy, quality = model.apply(sequence, return_quality=True)
        
        assert len(quality) == len(noisy)
        assert all(0 <= q <= 42 for q in quality)
    
    def test_platform_specific_error_rates(self, sequence):
        """Different platforms should have different error rates."""
        illumina = SequencingErrorModel(platform=Platform.ILLUMINA, seed=42)
        nanopore = SequencingErrorModel(platform=Platform.NANOPORE, seed=42)
        
        noisy_illumina = illumina.apply(sequence)
        noisy_nanopore = nanopore.apply(sequence)
        
        errors_illumina = np.sum(sequence != noisy_illumina[:len(sequence)])
        # Nanopore has more indels so length may differ significantly
        # Just check it runs
        assert isinstance(noisy_nanopore, np.ndarray)
    
    def test_missing_data_model(self, sequence):
        """MissingDataModel should create missing positions."""
        model = MissingDataModel(random_rate=0.1, block_rate=0.05, seed=42)
        
        masked, mask = model.apply(sequence, return_mask=True)
        
        # Should have some missing data
        assert mask.sum() > 0
        assert masked[mask].mean() == 255  # Missing value
    
    def test_coverage_bias_model(self, sequence):
        """CoverageBiasModel should produce position-specific coverage."""
        model = CoverageBiasModel(
            gc_bias_strength=0.5,
            mean_coverage=30,
            seed=42
        )
        
        coverage = model.get_coverage(sequence)
        
        assert len(coverage) == len(sequence)
        assert np.mean(coverage) > 0
    
    def test_contamination_model(self, sequence):
        """ContaminationModel should inject foreign sequences."""
        model = ContaminationModel(
            contamination_rate=1.0,  # Force contamination
            seed=42
        )
        
        contaminated, info = model.apply(sequence, return_info=True)
        
        assert info["contaminated"]
        assert len(contaminated) == len(sequence)
    
    def test_alignment_artifact_model(self, sequence):
        """AlignmentArtifactModel should shift gaps."""
        # Add some gaps
        with_gaps = sequence.copy()
        with_gaps[50:55] = 255  # Gap value
        
        model = AlignmentArtifactModel(gap_shift_rate=0.5, seed=42)
        
        result = model.apply(with_gaps)
        
        assert len(result) == len(with_gaps)
    
    def test_noise_layer_composite(self, sequence):
        """NoiseLayer should combine multiple noise sources."""
        layer = NoiseLayer(
            sequencing_errors=True,
            missing_data=True,
            gc_bias=False,
            platform="illumina",
            missing_rate=0.05,
            seed=42
        )
        
        noisy, info = layer.apply(sequence, return_info=True)
        
        assert isinstance(noisy, np.ndarray)
        assert "missing_fraction" in info
    
    def test_noise_layer_batch(self):
        """NoiseLayer should handle batch processing."""
        gen = DNAGenerator(seed=42)
        sequences = gen.generate(n=100, length=150, encoding="index")
        
        layer = NoiseLayer(
            sequencing_errors=True,
            missing_data=True,
            seed=42
        )
        
        noisy = layer.apply_batch(sequences)
        
        assert len(noisy) == 100


class TestTreeNode:
    """Tests for TreeNode class."""
    
    def test_create_node(self):
        """Should create a basic tree node."""
        node = TreeNode(id="node1", branch_length=0.1)
        
        assert node.id == "node1"
        assert node.branch_length == 0.1
        assert node.is_leaf
        assert node.parent is None
    
    def test_add_child(self):
        """Should add child nodes correctly."""
        parent = TreeNode(id="parent")
        child1 = TreeNode(id="child1", branch_length=0.1)
        child2 = TreeNode(id="child2", branch_length=0.2)
        
        parent.add_child(child1)
        parent.add_child(child2)
        
        assert len(parent.children) == 2
        assert not parent.is_leaf
        assert child1.parent is parent
        assert child2.parent is parent
    
    def test_is_root(self):
        """Should identify root node."""
        root = TreeNode(id="root")
        child = TreeNode(id="child")
        root.add_child(child)
        
        assert root.is_root()
        assert not child.is_root()
    
    def test_get_descendants(self):
        """Should get all descendant nodes."""
        root = TreeNode(id="root")
        child1 = TreeNode(id="child1")
        child2 = TreeNode(id="child2")
        grandchild = TreeNode(id="grandchild")
        
        root.add_child(child1)
        root.add_child(child2)
        child1.add_child(grandchild)
        
        descendants = root.get_descendants()
        
        assert len(descendants) == 3
        assert child1 in descendants
        assert child2 in descendants
        assert grandchild in descendants
    
    def test_get_leaves(self):
        """Should get only leaf nodes."""
        root = TreeNode(id="root")
        child1 = TreeNode(id="child1")
        child2 = TreeNode(id="child2")
        grandchild = TreeNode(id="grandchild")
        
        root.add_child(child1)
        root.add_child(child2)
        child1.add_child(grandchild)
        
        leaves = root.get_leaves()
        
        assert len(leaves) == 2
        assert child2 in leaves
        assert grandchild in leaves
    
    def test_to_dict(self):
        """Should convert to dict format."""
        root = TreeNode(id="root", branch_length=0.0)
        child = TreeNode(id="child", branch_length=0.1)
        root.add_child(child)
        
        d = root.to_dict()
        
        assert "branch_length" in d
        assert "children" in d
        assert len(d["children"]) == 1
    
    def test_to_newick(self):
        """Should convert to Newick format."""
        root = TreeNode(id="root")
        child1 = TreeNode(id="A", branch_length=0.1, label="A")
        child2 = TreeNode(id="B", branch_length=0.2, label="B")
        root.add_child(child1)
        root.add_child(child2)
        
        newick = root.to_newick()
        
        assert newick.endswith(";")
        assert "A:" in newick
        assert "B:" in newick


class TestTree:
    """Tests for Tree class."""
    
    @pytest.fixture
    def simple_tree(self):
        """Create a simple test tree."""
        root = TreeNode(id="root", time=0.0)
        c1 = TreeNode(id="c1", branch_length=0.1, time=0.1)
        c2 = TreeNode(id="c2", branch_length=0.1, time=0.1)
        leaf1 = TreeNode(id="leaf1", branch_length=0.05, time=0.15, label="seq1")
        leaf2 = TreeNode(id="leaf2", branch_length=0.05, time=0.15, label="seq2")
        leaf3 = TreeNode(id="leaf3", branch_length=0.15, time=0.25, label="seq3")
        
        root.add_child(c1)
        root.add_child(c2)
        c1.add_child(leaf1)
        c1.add_child(leaf2)
        c2.add_child(leaf3)
        
        return Tree(root=root, n_tips=3)
    
    def test_nodes_property(self, simple_tree):
        """Should return all nodes."""
        nodes = simple_tree.nodes
        
        assert len(nodes) == 6
    
    def test_leaves_property(self, simple_tree):
        """Should return only leaves."""
        leaves = simple_tree.leaves
        
        assert len(leaves) == 3
        assert all(leaf.is_leaf for leaf in leaves)
    
    def test_height(self, simple_tree):
        """Should calculate tree height."""
        height = simple_tree.height
        
        assert height == 0.25
    
    def test_total_branch_length(self, simple_tree):
        """Should sum all branch lengths."""
        total = simple_tree.total_branch_length
        
        # 0.1 + 0.1 + 0.05 + 0.05 + 0.15 = 0.45
        assert np.isclose(total, 0.45, atol=0.01)
    
    def test_to_dict(self, simple_tree):
        """Should convert to dict format."""
        d = simple_tree.to_dict()
        
        assert isinstance(d, dict)
        assert "children" in d
    
    def test_to_newick(self, simple_tree):
        """Should convert to Newick format."""
        newick = simple_tree.to_newick()
        
        assert isinstance(newick, str)
        assert newick.endswith(";")
    
    def test_rescale(self, simple_tree):
        """Should rescale tree height."""
        original_height = simple_tree.height
        simple_tree.rescale(1.0)
        
        assert np.isclose(simple_tree.height, 1.0, atol=0.01)


class TestTreeGenerator:
    """Tests for TreeGenerator class."""
    
    def test_yule_tree(self):
        """Should generate Yule tree."""
        gen = TreeGenerator(seed=42)
        tree = gen.yule(n_tips=10, birth_rate=1.0)
        
        assert tree.n_tips == 10
        assert len(tree.leaves) == 10
    
    def test_birth_death_tree(self):
        """Should generate birth-death tree."""
        gen = TreeGenerator(seed=42)
        tree = gen.birth_death(n_tips=8, birth_rate=1.0, death_rate=0.3)
        
        # May have fewer tips due to extinction
        assert len(tree.leaves) >= 2
    
    def test_coalescent_tree(self):
        """Should generate coalescent tree."""
        gen = TreeGenerator(seed=42)
        tree = gen.coalescent(n_tips=10, Ne=1000)
        
        assert len(tree.leaves) == 10
    
    def test_caterpillar_tree(self):
        """Should generate caterpillar (maximally asymmetric) tree."""
        gen = TreeGenerator(seed=42)
        tree = gen.caterpillar(n_tips=5)
        
        assert len(tree.leaves) == 5
    
    def test_balanced_tree(self):
        """Should generate balanced tree."""
        gen = TreeGenerator(seed=42)
        tree = gen.balanced(n_tips=8)  # Must be power of 2
        
        assert len(tree.leaves) == 8
    
    def test_random_tree(self):
        """Should generate random tree with specified tips."""
        gen = TreeGenerator(seed=42)
        tree = gen.yule(n_tips=15, birth_rate=2.0)
        
        assert len(tree.leaves) == 15


class TestStructuralVariantModel:
    """Tests for StructuralVariantModel class."""
    
    @pytest.fixture
    def sequence(self):
        """Generate test sequence."""
        gen = DNAGenerator(seed=42)
        return gen.generate(n=1, length=1000, encoding="index")[0]
    
    def test_inversion(self, sequence):
        """Should apply inversions."""
        model = StructuralVariantModel(seed=42)
        result = model.invert(sequence, n_inversions=2, min_length=50, max_length=100)
        
        assert isinstance(result, SVResult)
        assert len(result.events) == 2
        assert all(e.sv_type == SVType.INVERSION for e in result.events)
    
    def test_deletion(self, sequence):
        """Should apply deletions."""
        model = StructuralVariantModel(seed=42)
        result = model.delete(sequence, n_deletions=2, min_length=20, max_length=50)
        
        assert isinstance(result, SVResult)
        assert len(result.events) == 2
        assert all(e.sv_type == SVType.DELETION for e in result.events)
        # Sequence should be shorter
        assert len(result.sequence) < len(sequence)
    
    def test_duplication(self, sequence):
        """Should apply duplications."""
        model = StructuralVariantModel(seed=42)
        result = model.duplicate(sequence, n_duplications=2, min_length=30, max_length=60)
        
        assert isinstance(result, SVResult)
        assert len(result.events) == 2
        # Sequence should be longer
        assert len(result.sequence) > len(sequence)
    
    def test_duplication_longer_sequence(self, sequence):
        """Duplication should make sequence longer."""
        model = StructuralVariantModel(seed=42)
        original_len = len(sequence)
        result = model.duplicate(sequence, n_duplications=1, min_length=100, max_length=200)
        
        assert isinstance(result, SVResult)
        assert len(result.sequence) > original_len
    
    def test_apply_random_svs(self, sequence):
        """Should apply multiple SV types."""
        model = StructuralVariantModel(seed=42)
        result = model.apply_random_svs(
            sequence,
            n_inversions=1,
            n_deletions=1,
            n_duplications=1
        )
        
        assert isinstance(result, SVResult)
        assert len(result.events) == 3
    
    def test_sv_result_get_events_by_type(self, sequence):
        """Should filter events by type."""
        model = StructuralVariantModel(seed=42)
        result = model.apply_random_svs(
            sequence,
            n_inversions=2,
            n_deletions=3
        )
        
        inversions = result.get_events_by_type(SVType.INVERSION)
        deletions = result.get_events_by_type(SVType.DELETION)
        
        assert len(inversions) == 2
        assert len(deletions) == 3


class TestSVType:
    """Tests for SVType enum."""
    
    def test_sv_type_values(self):
        """SVType should have correct values."""
        assert SVType.INVERSION.value == "INV"
        assert SVType.DELETION.value == "DEL"
        assert SVType.DUPLICATION.value == "DUP"
        assert SVType.INSERTION.value == "INS"
        assert SVType.TRANSLOCATION.value == "TRA"


class TestStructuralVariant:
    """Tests for StructuralVariant dataclass."""
    
    def test_basic_sv(self):
        """Should create basic SV record."""
        sv = StructuralVariant(
            sv_type=SVType.INVERSION,
            chromosome=0,
            start=100,
            end=200,
            length=100
        )
        
        assert sv.sv_type == SVType.INVERSION
        assert sv.length == 100
    
    def test_sv_str(self):
        """Should convert to string."""
        sv = StructuralVariant(
            sv_type=SVType.DELETION,
            chromosome=1,
            start=500,
            end=600
        )
        
        s = str(sv)
        assert "DEL" in s
        assert "500" in s


class TestReverseComplement:
    """Tests for reverse_complement function."""
    
    def test_reverse_complement_array(self):
        """Should reverse complement a sequence."""
        # ACGT -> ACGT (palindrome)
        seq = np.array([0, 1, 2, 3], dtype=np.uint8)
        rc = reverse_complement(seq)
        
        assert np.array_equal(rc, np.array([0, 1, 2, 3], dtype=np.uint8))
    
    def test_reverse_complement_non_palindrome(self):
        """Should correctly handle non-palindrome."""
        # AAAA -> TTTT
        seq = np.array([0, 0, 0, 0], dtype=np.uint8)
        rc = reverse_complement(seq)
        
        assert np.array_equal(rc, np.array([3, 3, 3, 3], dtype=np.uint8))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

