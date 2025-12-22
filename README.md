# BioForge

**GPU-accelerated synthetic genomic data generation for machine learning**

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

BioForge generates realistic synthetic DNA and protein sequences with known ground truth, perfect for training and benchmarking ML models in computational biology.

## Features

- **Fast generation**: GPU-accelerated with CuPy, CPU fallback with NumPy
- **Realistic sequences**: Configurable GC content, amino acid frequencies, and evolutionary models
- **ML-ready outputs**: One-hot encoding, PyTorch Datasets, HDF5 export
- **Evolutionary simulation**: JC69, K80, HKY85, GTR substitution models
- **Comprehensive noise models**: Platform-specific sequencing errors, coverage bias, contamination
- **Population genetics**: Coalescent, structured coalescent, selection models
- **Structural variants**: Inversions, deletions, duplications, translocations
- **Motif insertion**: Insert known binding sites with ground truth positions
- **Data augmentation**: Reverse complement, masking, k-mer shuffling
- **Pre-built benchmarks**: Ready-to-use datasets for common ML tasks

## Quick Start

### Installation

```bash
# Basic installation
pip install bioforge

# With GPU support
pip install bioforge[gpu]

# With ML frameworks
pip install bioforge[ml]

# Everything
pip install bioforge[all]
```

### Generate DNA Sequences

```python
from bioforge import DNAGenerator

# Create generator with 50% GC content
gen = DNAGenerator(gc_content=0.5, seed=42)

# Generate 10,000 sequences of length 150bp
sequences = gen.generate(n=10000, length=150)
print(sequences.shape)  # (10000, 150)

# One-hot encoded for neural networks
onehot = gen.generate(n=10000, length=150, encoding="onehot")
print(onehot.shape)  # (10000, 150, 4)

# As strings for traditional tools
strings = gen.generate(n=100, length=150, encoding="string")
print(strings[0])  # "ATCGATCG..."
```

### Simulation Pipeline

```python
from bioforge import SimulationPipeline
from bioforge.models import HKY85, GammaRates

# Build a complete simulation pipeline
pipeline = (
    SimulationPipeline(seed=42)
    .generate(n=1000, length=500, gc_content=0.45)
    .evolve(
        HKY85(kappa=2.0, base_frequencies=[0.3, 0.2, 0.2, 0.3]),
        branch_length=0.1,
        track_mutations=True
    )
    .with_rate_variation(GammaRates(alpha=0.5, n_categories=4))
    .with_indels(insertion_rate=0.01, deletion_rate=0.01)
    .add_noise(platform="illumina", error_rate=1.0)
)

# Execute the pipeline
result = pipeline.run()
print(f"Generated {result.n_sequences} sequences")
print(f"Mutation positions tracked: {len(result.mutation_positions)}")
```

### Pre-built Benchmarks

```python
from bioforge import get_benchmark, list_benchmarks

# See available benchmarks
print(list_benchmarks())

# Get a benchmark dataset
dataset = get_benchmark("promoter_classification", n_samples=10000, seed=42)

# Ready for ML
train, test = dataset.train_test_split(test_size=0.2)
X_train, y_train = train.sequences, train.labels
```

### Motif Discovery Data

```python
from bioforge import DNAGenerator
from bioforge.generators import MotifInserter, tata_box, e_box

# Generate background sequences
gen = DNAGenerator(gc_content=0.5, seed=42)
sequences = gen.generate(n=1000, length=200, encoding="index")

# Insert motifs with known positions
inserter = MotifInserter(seed=42)
inserter.add_motif(tata_box(), frequency=0.4)
inserter.add_motif(e_box(), frequency=0.3)

result = inserter.insert(sequences)
print(f"Sequences with motifs: {result.n_positive}")
# Access ground truth positions via result.positions
```

### Export for ML Pipelines

```python
from bioforge.io import write_fasta, write_fastq, to_hdf5, to_torch_dataset

# Save as FASTA
write_fasta(sequences, "sequences.fa", sequence_type="dna")

# Save as FASTQ with quality scores
from bioforge.io import generate_quality_scores
quality = generate_quality_scores(n_sequences=1000, length=150)
write_fastq(sequences, "reads.fq", quality_scores=quality)

# Save as HDF5 (compressed, good for large datasets)
to_hdf5(sequences, "dataset.h5", labels=labels)

# Create PyTorch Dataset
from torch.utils.data import DataLoader
dataset = to_torch_dataset(sequences, labels)
loader = DataLoader(dataset, batch_size=32, shuffle=True)
```

### Data Augmentation

```python
from bioforge import SequenceAugmenter

aug = SequenceAugmenter(seed=42)

# Reverse complement
rc_seqs = aug.reverse_complement(sequences)

# Random mutations (with transition bias)
mutated = aug.random_mutation(sequences, rate=0.05)

# BERT-style masking
masked, labels = aug.mask_random(sequences, mask_rate=0.15)

# Create augmented dataset
X_aug, y_aug = aug.create_augmented_dataset(
    sequences, labels,
    augmentation_factor=3
)
```

### GPU Acceleration

```python
# Enable GPU (requires CuPy)
gen = DNAGenerator(gc_content=0.5, use_gpu=True)

# Generate 1M sequences blazingly fast
sequences = gen.generate(n=1_000_000, length=150)
```

## Benchmarks

| Operation | CPU (NumPy) | GPU (CuPy) | Speedup |
|-----------|-------------|------------|---------|
| 100K seqs × 150bp | 2.3s | 0.08s | **29x** |
| 1M seqs × 150bp | 23s | 0.7s | **33x** |
| 100K seqs one-hot | 4.1s | 0.12s | **34x** |

*Benchmarked on AMD Ryzen 7 7700X (CPU) and RTX 5070ti (GPU)*

##  Available Models

### Sequence Generators
- `DNAGenerator` - DNA sequences with configurable GC content
- `RNAGenerator` - RNA sequences (U instead of T)
- `ProteinGenerator` - Protein sequences with amino acid frequencies
- `CodonGenerator` - Codon-aware coding sequences with usage bias

### Evolutionary Models
- **Substitution**: JC69, K80, HKY85, GTR
- **Rate variation**: GammaRates, InvariantSites, GammaInvariant, FreeRates, CodonRates
- **Indels**: IndelModel, TKF91, TKF92
- **Tree generation**: Yule, Birth-Death, Coalescent, Balanced, Caterpillar

### Genome Evolution
- BirthDeathModel (gene duplication/loss)
- WholeGenomeDuplication (WGD)
- SegmentalDuplication
- GeneConversion
- StructuralVariantModel (inversions, translocations, CNVs)

### Population Genetics
- Coalescent
- StructuredCoalescent (multiple populations)
- SelectionModel (purifying, positive, balancing)
- DemographicModel (bottlenecks, expansions)

### Noise Models
- SequencingErrorModel (Illumina, PacBio, Nanopore)
- MissingDataModel
- CoverageBiasModel
- ContaminationModel
- AlignmentArtifactModel
- NoiseLayer (combines multiple sources)

## Roadmap

- [x] DNA/RNA/Protein sequence generation
- [x] Evolutionary models (JC69, K80, HKY85, GTR)
- [x] Rate heterogeneity (Gamma, +I, codon models)
- [x] Indel simulation (IndelModel, TKF91/92)
- [x] Structural variants (inversions, translocations, CNVs)
- [x] Population genetics (coalescent, selection)
- [x] Noise models (sequencing errors, contamination)
- [x] Motif insertion with ground truth positions
- [x] FASTA/FASTQ I/O with quality scores
- [x] HDF5/NumPy/PyTorch export
- [x] Simulation pipeline for chaining models
- [x] Pre-built ML benchmarks
- [x] Data augmentation utilities
- [ ] Custom CUDA kernels for maximum performance
- [ ] Integration with msprime/tskit

## Citation

If you use BioForge in your research, please cite:

```bibtex
@software{bioforge,
  author = {Kessler, Mark},
  title = {BioForge: GPU-accelerated synthetic genomic data generation},
  url = {https://github.com/markkessler66/bioforge},
  year = {2024}
}
```

## Contributing

Contributions welcome! Please check out our [contributing guidelines](CONTRIBUTING.md).

## License

MIT License - see [LICENSE](LICENSE) for details.
