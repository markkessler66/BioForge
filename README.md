# 🧬 BioForge

**GPU-accelerated synthetic genomic data generation for machine learning**

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

BioForge generates realistic synthetic DNA and protein sequences with known ground truth, perfect for training and benchmarking ML models in computational biology.

## ✨ Features

- **Fast generation**: GPU-accelerated with CuPy, CPU fallback with NumPy
- **Realistic sequences**: Configurable GC content, amino acid frequencies, and evolutionary models
- **ML-ready outputs**: One-hot encoding, PyTorch Datasets, HDF5 export
- **Evolutionary simulation**: JC69, K80, HKY85, and GTR substitution models
- **Ground truth labels**: Know exactly what mutations occurred and where

## 🚀 Quick Start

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

### Generate Protein Sequences

```python
from bioforge import ProteinGenerator

gen = ProteinGenerator(seed=42)

# Generate with natural amino acid frequencies
sequences = gen.generate(n=1000, length=200, encoding="onehot")
print(sequences.shape)  # (1000, 200, 20)

# Bias toward hydrophobic sequences (e.g., for membrane proteins)
hydrophobic = gen.generate_with_properties(
    n=1000, 
    length=200, 
    target_hydrophobicity=2.0
)
```

### Simulate Evolution

```python
from bioforge import DNAGenerator
from bioforge.models import HKY85

# Generate ancestral sequence
gen = DNAGenerator(gc_content=0.4, seed=42)
ancestor = gen.generate(n=1, length=1000, encoding="index")[0]

# Evolve along branches with HKY85 model
model = HKY85(kappa=2.0, base_frequencies=[0.3, 0.2, 0.2, 0.3])

# Simulate descendant after 0.1 substitutions/site
descendant = model.evolve_sequence(ancestor, branch_length=0.1)

# Simulate along a tree
tree = {
    'children': [
        {'branch_length': 0.05, 'children': [
            {'branch_length': 0.03, 'children': []},
            {'branch_length': 0.04, 'children': []}
        ]},
        {'branch_length': 0.08, 'children': []}
    ]
}
all_sequences = model.simulate_along_tree(ancestor, tree)
```

### Export for ML Pipelines

```python
from bioforge import DNAGenerator
from bioforge.io import write_fasta, to_hdf5, to_torch_dataset

gen = DNAGenerator(seed=42)
sequences = gen.generate(n=50000, length=200, encoding="index")
labels = np.random.randint(0, 2, size=50000)  # Binary classification

# Save as FASTA
write_fasta(sequences, "sequences.fa", sequence_type="dna")

# Save as HDF5 (compressed, good for large datasets)
to_hdf5(sequences, "dataset.h5", labels=labels)

# Create PyTorch Dataset
dataset = to_torch_dataset(sequences, labels)
loader = DataLoader(dataset, batch_size=32, shuffle=True)
```

### GPU Acceleration

```python
# Enable GPU (requires CuPy)
gen = DNAGenerator(gc_content=0.5, use_gpu=True)

# Generate 1M sequences blazingly fast
sequences = gen.generate(n=1_000_000, length=150)
```

## 📊 Benchmarks

| Operation | CPU (NumPy) | GPU (CuPy) | Speedup |
|-----------|-------------|------------|---------|
| 100K seqs × 150bp | 2.3s | 0.08s | **29x** |
| 1M seqs × 150bp | 23s | 0.7s | **33x** |
| 100K seqs one-hot | 4.1s | 0.12s | **34x** |

*Benchmarked on Intel i9-13900K (CPU) and RTX 4090 (GPU)*

## 🧪 Use Cases

### Training Data for Sequence Classification

```python
# Generate positive examples (high GC promoter regions)
pos_gen = DNAGenerator(gc_content=0.65, seed=42)
positives = pos_gen.generate(n=5000, length=200, encoding="onehot")

# Generate negative examples (random genomic background)
neg_gen = DNAGenerator(gc_content=0.40, seed=43)
negatives = neg_gen.generate(n=5000, length=200, encoding="onehot")

# Combine for training
X = np.vstack([positives, negatives])
y = np.array([1]*5000 + [0]*5000)
```

### Benchmarking Phylogenetic Methods

```python
from bioforge.models import GTR

# Simulate under known model
model = GTR(
    rates=[1.0, 2.0, 1.0, 1.0, 2.0, 1.0],  # Known rates
    base_frequencies=[0.3, 0.2, 0.2, 0.3]
)

# Generate data, then test if your method recovers the true parameters
```

### Augmenting Real Datasets

```python
# Load real sequences, generate similar synthetic ones
from bioforge.io import read_fasta

real_seqs = read_fasta("real_data.fa", encoding="index")
gc_content = np.mean((real_seqs == 1) | (real_seqs == 2))  # Estimate GC

gen = DNAGenerator(gc_content=gc_content)
synthetic = gen.generate(n=len(real_seqs), length=real_seqs.shape[1])
```

## 🗺️ Roadmap

- [x] DNA sequence generation
- [x] Protein sequence generation  
- [x] Evolutionary models (JC69, K80, HKY85, GTR)
- [x] FASTA I/O
- [x] HDF5 / NumPy / PyTorch export
- [ ] Indel simulation
- [ ] Structural variant generation
- [ ] Motif insertion with known positions
- [ ] FASTQ output with quality scores
- [ ] Custom CUDA kernels for maximum performance

## 📖 Citation

If you use BioForge in your research, please cite:

```bibtex
@software{bioforge,
  author = {Kessler, Mark},
  title = {BioForge: GPU-accelerated synthetic genomic data generation},
  url = {https://github.com/markkessler66/bioforge},
  year = {2024}
}
```

## 🤝 Contributing

Contributions welcome! Please check out our [contributing guidelines](CONTRIBUTING.md).

## 📄 License

MIT License - see [LICENSE](LICENSE) for details.
