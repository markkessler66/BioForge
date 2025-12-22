"""
BioForge: GPU-accelerated synthetic genomic data generation for ML

A performance library for generating synthetic biological sequence data
with full reproducibility and provenance tracking.
"""

__version__ = "0.1.0"
__author__ = "Mark Kessler"

from bioforge.generators.dna import DNAGenerator
from bioforge.generators.protein import ProteinGenerator
from bioforge.generators.rna import RNAGenerator
from bioforge.generators.codon import CodonGenerator
from bioforge.pipeline import (
    SimulationPipeline,
    PipelineResult,
    phylogenetic_benchmark,
    sequencing_simulation,
    population_genetics_simulation,
)
from bioforge.benchmarks import (
    BenchmarkDataset,
    get_benchmark,
    list_benchmarks,
    gc_content_classification,
    promoter_classification,
    motif_discovery_benchmark,
)
from bioforge.augmentation import (
    SequenceAugmenter,
    reverse_complement,
    one_hot_encode,
    index_encode,
    string_encode,
)

# Registry is imported lazily to avoid circular imports and
# to keep the core package lightweight

__all__ = [
    # Core generators
    "DNAGenerator",
    "ProteinGenerator",
    "RNAGenerator",
    "CodonGenerator",
    # Pipeline
    "SimulationPipeline",
    "PipelineResult",
    "phylogenetic_benchmark",
    "sequencing_simulation",
    "population_genetics_simulation",
    # Benchmarks
    "BenchmarkDataset",
    "get_benchmark",
    "list_benchmarks",
    "gc_content_classification",
    "promoter_classification",
    "motif_discovery_benchmark",
    # Augmentation
    "SequenceAugmenter",
    "reverse_complement",
    "one_hot_encode",
    "index_encode",
    "string_encode",
    # Version info
    "__version__",
    "__author__",
]


def __getattr__(name):
    """Lazy import of registry module."""
    if name == "registry":
        from bioforge import registry
        return registry
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
