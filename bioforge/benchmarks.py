"""
Pre-built benchmark scenarios for common ML tasks in computational biology.

Provides ready-to-use datasets and pipelines for:
- Sequence classification
- Motif discovery
- Variant calling
- Phylogenetic analysis
- Noise tolerance testing
"""

import numpy as np
from typing import Optional, Tuple, Dict, List, Any
from dataclasses import dataclass

from bioforge.generators.dna import DNAGenerator
from bioforge.generators.protein import ProteinGenerator
from bioforge.generators.motif import Motif, MotifInserter, tata_box, e_box, sp1_site
from bioforge.models.evolution import JC69, HKY85
from bioforge.models.noise import NoiseLayer, Platform
from bioforge.pipeline import SimulationPipeline


@dataclass
class BenchmarkDataset:
    """A benchmark dataset with sequences, labels, and metadata."""
    name: str
    description: str
    sequences: np.ndarray
    labels: np.ndarray
    metadata: Dict[str, Any]
    
    # Optional additional data
    positions: Optional[List] = None  # For motif discovery: motif positions
    ancestral: Optional[np.ndarray] = None  # For phylogenetics
    
    @property
    def n_samples(self) -> int:
        return len(self.sequences)
    
    @property
    def n_classes(self) -> int:
        return len(np.unique(self.labels))
    
    @property
    def sequence_length(self) -> int:
        return self.sequences.shape[1] if self.sequences.ndim == 2 else len(self.sequences[0])
    
    def train_test_split(
        self,
        test_size: float = 0.2,
        seed: Optional[int] = None
    ) -> Tuple["BenchmarkDataset", "BenchmarkDataset"]:
        """
        Split dataset into train and test sets.
        
        Parameters
        ----------
        test_size : float
            Fraction of data for testing.
        seed : int, optional
            Random seed.
            
        Returns
        -------
        train : BenchmarkDataset
        test : BenchmarkDataset
        """
        rng = np.random.default_rng(seed)
        n = self.n_samples
        indices = rng.permutation(n)
        
        n_test = int(n * test_size)
        test_idx = indices[:n_test]
        train_idx = indices[n_test:]
        
        train = BenchmarkDataset(
            name=f"{self.name}_train",
            description=f"Training split of {self.name}",
            sequences=self.sequences[train_idx],
            labels=self.labels[train_idx],
            metadata={**self.metadata, "split": "train", "n_original": n},
            positions=[self.positions[i] for i in train_idx] if self.positions else None,
            ancestral=self.ancestral[train_idx] if self.ancestral is not None else None
        )
        
        test = BenchmarkDataset(
            name=f"{self.name}_test",
            description=f"Test split of {self.name}",
            sequences=self.sequences[test_idx],
            labels=self.labels[test_idx],
            metadata={**self.metadata, "split": "test", "n_original": n},
            positions=[self.positions[i] for i in test_idx] if self.positions else None,
            ancestral=self.ancestral[test_idx] if self.ancestral is not None else None
        )
        
        return train, test
    
    def to_onehot(self, n_classes: int = 4) -> np.ndarray:
        """Convert sequences to one-hot encoding."""
        n, length = self.sequences.shape
        onehot = np.zeros((n, length, n_classes), dtype=np.float32)
        
        batch_idx = np.arange(n)[:, None]
        pos_idx = np.arange(length)[None, :]
        onehot[batch_idx, pos_idx, self.sequences] = 1
        
        return onehot


# =============================================================================
# Sequence Classification Benchmarks
# =============================================================================

def gc_content_classification(
    n_samples: int = 10000,
    sequence_length: int = 200,
    n_classes: int = 2,
    seed: Optional[int] = None
) -> BenchmarkDataset:
    """
    Binary classification based on GC content.
    
    Easy baseline task: distinguish high-GC from low-GC sequences.
    
    Parameters
    ----------
    n_samples : int
        Total number of samples.
    sequence_length : int
        Length of each sequence.
    n_classes : int
        Number of classes (2 for binary, more for multi-class).
    seed : int, optional
        Random seed.
        
    Returns
    -------
    BenchmarkDataset
        Dataset with sequences and GC-based labels.
    """
    rng = np.random.default_rng(seed)
    
    samples_per_class = n_samples // n_classes
    sequences = []
    labels = []
    
    if n_classes == 2:
        gc_levels = [0.3, 0.7]  # Low and high GC
    else:
        gc_levels = np.linspace(0.2, 0.8, n_classes)
    
    for class_idx, gc in enumerate(gc_levels):
        gen = DNAGenerator(gc_content=gc, seed=rng.integers(2**31))
        seqs = gen.generate(n=samples_per_class, length=sequence_length, encoding="index")
        sequences.append(seqs)
        labels.extend([class_idx] * samples_per_class)
    
    sequences = np.vstack(sequences)
    labels = np.array(labels, dtype=np.int32)
    
    # Shuffle
    perm = rng.permutation(len(labels))
    sequences = sequences[perm]
    labels = labels[perm]
    
    return BenchmarkDataset(
        name="gc_content_classification",
        description=f"Classify sequences by GC content ({n_classes} classes)",
        sequences=sequences,
        labels=labels,
        metadata={
            "task": "classification",
            "n_classes": n_classes,
            "gc_levels": gc_levels,
            "difficulty": "easy"
        }
    )


def promoter_classification(
    n_samples: int = 10000,
    sequence_length: int = 200,
    seed: Optional[int] = None
) -> BenchmarkDataset:
    """
    Classify promoter vs non-promoter sequences.
    
    Promoter sequences contain TATA box and/or other promoter motifs.
    
    Parameters
    ----------
    n_samples : int
        Total samples (half positive, half negative).
    sequence_length : int
        Sequence length.
    seed : int, optional
        Random seed.
        
    Returns
    -------
    BenchmarkDataset
        Dataset with promoter/non-promoter labels.
    """
    rng = np.random.default_rng(seed)
    
    n_positive = n_samples // 2
    n_negative = n_samples - n_positive
    
    # Generate background sequences
    gen = DNAGenerator(gc_content=0.5, seed=rng.integers(2**31))
    all_seqs = gen.generate(n=n_samples, length=sequence_length, encoding="index")
    
    # Add promoter motifs to positive class
    inserter = MotifInserter(seed=rng.integers(2**31))
    inserter.add_motif(tata_box(seed=rng.integers(2**31)), frequency=1.0)
    inserter.add_motif(sp1_site(seed=rng.integers(2**31)), frequency=0.5)
    
    result = inserter.insert(all_seqs[:n_positive], position="center")
    
    sequences = np.vstack([result.sequences, all_seqs[n_positive:]])
    labels = np.array([1] * n_positive + [0] * n_negative, dtype=np.int32)
    
    # Shuffle
    perm = rng.permutation(n_samples)
    sequences = sequences[perm]
    labels = labels[perm]
    
    return BenchmarkDataset(
        name="promoter_classification",
        description="Classify promoter vs non-promoter sequences",
        sequences=sequences,
        labels=labels,
        metadata={
            "task": "classification",
            "n_classes": 2,
            "motifs": ["TATA_box", "Sp1"],
            "difficulty": "medium"
        }
    )


# =============================================================================
# Motif Discovery Benchmarks
# =============================================================================

def motif_discovery_benchmark(
    n_samples: int = 1000,
    sequence_length: int = 200,
    motif_frequency: float = 0.5,
    seed: Optional[int] = None
) -> BenchmarkDataset:
    """
    Benchmark for motif discovery algorithms.
    
    Sequences contain hidden motifs at known positions.
    Perfect for testing ChIP-seq peak callers or motif finders.
    
    Parameters
    ----------
    n_samples : int
        Number of sequences.
    sequence_length : int
        Sequence length.
    motif_frequency : float
        Fraction of sequences containing motif.
    seed : int, optional
        Random seed.
        
    Returns
    -------
    BenchmarkDataset
        Dataset with ground truth motif positions.
    """
    rng = np.random.default_rng(seed)
    
    # Generate background
    gen = DNAGenerator(gc_content=0.5, seed=rng.integers(2**31))
    sequences = gen.generate(n=n_samples, length=sequence_length, encoding="index")
    
    # Create E-box motif (bHLH binding site - common TF motif)
    motif = e_box(seed=rng.integers(2**31))
    
    inserter = MotifInserter(seed=rng.integers(2**31))
    inserter.add_motif(motif, frequency=motif_frequency)
    
    result = inserter.insert(sequences, position="random")
    
    return BenchmarkDataset(
        name="motif_discovery",
        description=f"Find E-box motifs in sequences (freq={motif_frequency})",
        sequences=result.sequences,
        labels=result.labels,
        metadata={
            "task": "motif_discovery",
            "motif": "E_box",
            "motif_consensus": "CANNTG",
            "frequency": motif_frequency,
            "difficulty": "medium"
        },
        positions=result.positions
    )


def multi_motif_benchmark(
    n_samples: int = 1000,
    sequence_length: int = 500,
    n_motifs_per_seq: Tuple[int, int] = (1, 5),
    seed: Optional[int] = None
) -> BenchmarkDataset:
    """
    Benchmark with multiple motif instances per sequence.
    
    Tests ability to find all instances, not just presence/absence.
    
    Parameters
    ----------
    n_samples : int
        Number of sequences.
    sequence_length : int
        Sequence length.
    n_motifs_per_seq : tuple
        Range of motif instances per sequence.
    seed : int, optional
        Random seed.
    """
    rng = np.random.default_rng(seed)
    
    gen = DNAGenerator(gc_content=0.5, seed=rng.integers(2**31))
    sequences = gen.generate(n=n_samples, length=sequence_length, encoding="index")
    
    # Multiple motif types
    inserter = MotifInserter(seed=rng.integers(2**31))
    inserter.add_motif(tata_box(seed=rng.integers(2**31)), frequency=1.0)
    inserter.add_motif(e_box(seed=rng.integers(2**31)), frequency=1.0)
    inserter.add_motif(sp1_site(seed=rng.integers(2**31)), frequency=1.0)
    
    result = inserter.insert_multiple(
        sequences,
        n_instances=n_motifs_per_seq,
        min_spacing=20
    )
    
    # Create regression labels (count of motifs)
    labels = np.array([len(pos) for pos in result.positions], dtype=np.int32)
    
    return BenchmarkDataset(
        name="multi_motif_benchmark",
        description="Find multiple motif instances per sequence",
        sequences=result.sequences,
        labels=labels,
        metadata={
            "task": "motif_counting",
            "motifs": ["TATA_box", "E_box", "Sp1"],
            "n_motifs_range": n_motifs_per_seq,
            "difficulty": "hard"
        },
        positions=result.positions
    )


# =============================================================================
# Variant Detection Benchmarks
# =============================================================================

def snp_detection_benchmark(
    n_samples: int = 5000,
    sequence_length: int = 200,
    mutation_rate: float = 0.05,
    seed: Optional[int] = None
) -> BenchmarkDataset:
    """
    Benchmark for SNP detection.
    
    Sequences are evolved from ancestors with known mutation positions.
    
    Parameters
    ----------
    n_samples : int
        Number of sequences.
    sequence_length : int
        Sequence length.
    mutation_rate : float
        Expected mutations per site.
    seed : int, optional
        Random seed.
    """
    pipeline = (
        SimulationPipeline(seed=seed)
        .generate(n=n_samples, length=sequence_length, gc_content=0.5)
        .evolve(JC69(seed=seed), branch_length=mutation_rate, track_mutations=True)
    )
    
    result = pipeline.run()
    
    # Create per-position labels (1 = mutated, 0 = unchanged)
    labels = np.zeros((n_samples, sequence_length), dtype=np.int32)
    for i, positions in enumerate(result.mutation_positions):
        labels[i, positions] = 1
    
    return BenchmarkDataset(
        name="snp_detection",
        description=f"Detect SNPs (mutation rate={mutation_rate})",
        sequences=result.sequences,
        labels=labels.sum(axis=1),  # Total mutations per sequence
        metadata={
            "task": "variant_detection",
            "mutation_rate": mutation_rate,
            "per_position_labels": labels,
            "difficulty": "medium"
        },
        ancestral=result.ancestral
    )


def noise_robustness_benchmark(
    n_samples: int = 5000,
    sequence_length: int = 150,
    error_rates: List[float] = [0.0, 0.5, 1.0, 2.0, 5.0],
    seed: Optional[int] = None
) -> Dict[str, BenchmarkDataset]:
    """
    Test model robustness to sequencing errors.
    
    Returns multiple datasets with increasing error rates.
    
    Parameters
    ----------
    n_samples : int
        Samples per error level.
    sequence_length : int
        Sequence length.
    error_rates : list
        Error rate multipliers to test.
    seed : int, optional
        Random seed.
        
    Returns
    -------
    dict
        Mapping from error rate to BenchmarkDataset.
    """
    rng = np.random.default_rng(seed)
    
    # Generate base sequences with known class structure (GC-based)
    gen_low = DNAGenerator(gc_content=0.3, seed=rng.integers(2**31))
    gen_high = DNAGenerator(gc_content=0.7, seed=rng.integers(2**31))
    
    n_each = n_samples // 2
    seqs_low = gen_low.generate(n=n_each, length=sequence_length, encoding="index")
    seqs_high = gen_high.generate(n=n_each, length=sequence_length, encoding="index")
    
    clean_seqs = np.vstack([seqs_low, seqs_high])
    labels = np.array([0] * n_each + [1] * n_each, dtype=np.int32)
    
    # Shuffle
    perm = rng.permutation(n_samples)
    clean_seqs = clean_seqs[perm]
    labels = labels[perm]
    
    datasets = {}
    
    for rate in error_rates:
        if rate == 0:
            noisy_seqs = clean_seqs.copy()
        else:
            noise = NoiseLayer(
                sequencing_errors=True,
                missing_data=False,
                platform="illumina",
                error_rate_multiplier=rate,
                seed=rng.integers(2**31)
            )
            noisy_seqs = noise.apply_batch(clean_seqs)
            if isinstance(noisy_seqs, list):
                # Pad to same length if needed
                max_len = max(len(s) for s in noisy_seqs)
                padded = np.zeros((n_samples, max_len), dtype=np.uint8)
                for i, s in enumerate(noisy_seqs):
                    padded[i, :len(s)] = s
                noisy_seqs = padded
        
        datasets[f"error_{rate}x"] = BenchmarkDataset(
            name=f"noise_robustness_{rate}x",
            description=f"Classification with {rate}x error rate",
            sequences=noisy_seqs,
            labels=labels.copy(),
            metadata={
                "task": "noise_robustness",
                "error_rate": rate,
                "clean_sequences": clean_seqs if rate == error_rates[0] else None
            }
        )
    
    return datasets


# =============================================================================
# Phylogenetic Benchmarks
# =============================================================================

def phylogenetic_clustering_benchmark(
    n_families: int = 10,
    sequences_per_family: int = 50,
    sequence_length: int = 500,
    within_family_divergence: float = 0.05,
    between_family_divergence: float = 0.3,
    seed: Optional[int] = None
) -> BenchmarkDataset:
    """
    Benchmark for phylogenetic clustering/classification.
    
    Generates sequence families where within-family divergence is lower
    than between-family divergence.
    
    Parameters
    ----------
    n_families : int
        Number of sequence families/clusters.
    sequences_per_family : int
        Sequences per family.
    sequence_length : int
        Sequence length.
    within_family_divergence : float
        Branch length for within-family evolution.
    between_family_divergence : float
        Divergence between family ancestors.
    seed : int, optional
        Random seed.
    """
    rng = np.random.default_rng(seed)
    
    sequences = []
    labels = []
    
    # Generate common ancestor
    gen = DNAGenerator(gc_content=0.5, seed=rng.integers(2**31))
    common_ancestor = gen.generate(n=1, length=sequence_length, encoding="index")[0]
    
    model = HKY85(kappa=2.0, seed=rng.integers(2**31))
    
    for family_idx in range(n_families):
        # Evolve family ancestor from common ancestor
        family_ancestor = model.evolve_sequence(common_ancestor, between_family_divergence)
        
        # Generate family members
        for _ in range(sequences_per_family):
            member = model.evolve_sequence(family_ancestor, within_family_divergence)
            sequences.append(member)
            labels.append(family_idx)
    
    sequences = np.stack(sequences)
    labels = np.array(labels, dtype=np.int32)
    
    # Shuffle
    perm = rng.permutation(len(labels))
    sequences = sequences[perm]
    labels = labels[perm]
    
    return BenchmarkDataset(
        name="phylogenetic_clustering",
        description=f"Cluster {n_families} sequence families",
        sequences=sequences,
        labels=labels,
        metadata={
            "task": "clustering",
            "n_families": n_families,
            "within_divergence": within_family_divergence,
            "between_divergence": between_family_divergence,
            "difficulty": "medium"
        }
    )


# =============================================================================
# Convenience Function
# =============================================================================

def list_benchmarks() -> List[str]:
    """List all available benchmark scenarios."""
    return [
        "gc_content_classification",
        "promoter_classification",
        "motif_discovery_benchmark",
        "multi_motif_benchmark",
        "snp_detection_benchmark",
        "noise_robustness_benchmark",
        "phylogenetic_clustering_benchmark",
    ]


def get_benchmark(
    name: str,
    seed: Optional[int] = None,
    **kwargs
) -> BenchmarkDataset:
    """
    Get a benchmark dataset by name.
    
    Parameters
    ----------
    name : str
        Benchmark name.
    seed : int, optional
        Random seed.
    **kwargs
        Additional arguments passed to benchmark function.
        
    Returns
    -------
    BenchmarkDataset
        The requested benchmark dataset.
    """
    benchmarks = {
        "gc_content_classification": gc_content_classification,
        "promoter_classification": promoter_classification,
        "motif_discovery_benchmark": motif_discovery_benchmark,
        "multi_motif_benchmark": multi_motif_benchmark,
        "snp_detection_benchmark": snp_detection_benchmark,
        "phylogenetic_clustering_benchmark": phylogenetic_clustering_benchmark,
    }
    
    if name not in benchmarks:
        raise ValueError(f"Unknown benchmark: {name}. Available: {list(benchmarks.keys())}")
    
    return benchmarks[name](seed=seed, **kwargs)

