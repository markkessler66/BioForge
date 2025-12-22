"""
BioForge ML Training Example

Demonstrates how to use BioForge for machine learning tasks:
- Generating training data with ground truth labels
- Using benchmark datasets
- Data augmentation
- PyTorch integration
"""

import numpy as np
from bioforge import (
    DNAGenerator,
    get_benchmark,
    list_benchmarks,
    SequenceAugmenter,
    one_hot_encode,
)
from bioforge.generators import MotifInserter, Motif, tata_box, e_box
from bioforge.io import to_torch_dataset, SequenceDataset

# Check if PyTorch is available
try:
    import torch
    from torch.utils.data import DataLoader
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def main():
    print("=" * 60)
    print("BioForge ML Training Examples")
    print("=" * 60)
    
    # =========================================================================
    # Example 1: Binary Classification (GC Content)
    # =========================================================================
    print("\n" + "-" * 60)
    print("1. Binary Classification Dataset")
    print("-" * 60)
    
    # Generate sequences with different GC content
    gen_low = DNAGenerator(gc_content=0.3, seed=42)
    gen_high = DNAGenerator(gc_content=0.7, seed=43)
    
    n_samples = 5000
    low_gc = gen_low.generate(n=n_samples // 2, length=200, encoding="index")
    high_gc = gen_high.generate(n=n_samples // 2, length=200, encoding="index")
    
    X = np.vstack([low_gc, high_gc])
    y = np.array([0] * (n_samples // 2) + [1] * (n_samples // 2), dtype=np.int32)
    
    # Shuffle
    perm = np.random.default_rng(42).permutation(n_samples)
    X, y = X[perm], y[perm]
    
    print(f"   Created dataset: {X.shape}")
    print(f"   Labels: {np.sum(y == 0)} low-GC, {np.sum(y == 1)} high-GC")
    
    # Convert to one-hot for neural network
    X_onehot = one_hot_encode(X)
    print(f"   One-hot shape: {X_onehot.shape}")
    
    # =========================================================================
    # Example 2: Using Benchmark Datasets
    # =========================================================================
    print("\n" + "-" * 60)
    print("2. Pre-built Benchmark Datasets")
    print("-" * 60)
    
    print(f"   Available benchmarks: {list_benchmarks()}")
    
    # Get promoter classification benchmark
    dataset = get_benchmark("promoter_classification", n_samples=2000, seed=42)
    
    print(f"   Benchmark: {dataset.name}")
    print(f"   Description: {dataset.description}")
    print(f"   Samples: {dataset.n_samples}")
    print(f"   Classes: {dataset.n_classes}")
    
    # Split into train/test
    train, test = dataset.train_test_split(test_size=0.2, seed=42)
    print(f"   Train: {train.n_samples}, Test: {test.n_samples}")
    
    # =========================================================================
    # Example 3: Motif Discovery Training Data
    # =========================================================================
    print("\n" + "-" * 60)
    print("3. Motif Discovery Training Data")
    print("-" * 60)
    
    # Generate background sequences
    gen = DNAGenerator(gc_content=0.5, seed=42)
    sequences = gen.generate(n=1000, length=200, encoding="index")
    
    # Insert motifs with known positions
    inserter = MotifInserter(seed=42)
    inserter.add_motif(tata_box(seed=42), frequency=0.4)
    inserter.add_motif(e_box(seed=42), frequency=0.3)
    
    result = inserter.insert(sequences)
    
    print(f"   Sequences with TATA box: {result.n_positive}")
    print(f"   Background sequences: {result.n_negative}")
    
    # Show some motif positions
    for i, positions in enumerate(result.positions[:3]):
        if positions:
            pos_str = ", ".join(f"{p.motif_name}@{p.position}" for p in positions)
            print(f"   Seq {i}: {pos_str}")
    
    # =========================================================================
    # Example 4: Data Augmentation
    # =========================================================================
    print("\n" + "-" * 60)
    print("4. Data Augmentation")
    print("-" * 60)
    
    # Original data
    X = gen.generate(n=100, length=150, encoding="index")
    y = np.random.randint(0, 2, size=100)
    
    print(f"   Original dataset: {X.shape}")
    
    # Apply augmentation
    aug = SequenceAugmenter(seed=42)
    
    # Create augmented dataset (2x size)
    X_aug, y_aug = aug.create_augmented_dataset(
        X, y,
        augmentation_factor=3,
        augmentations=["reverse_complement", "random_mutation"]
    )
    
    print(f"   Augmented dataset: {X_aug.shape}")
    print(f"   Augmentation factor: 3x")
    
    # Individual augmentations
    X_rc = aug.reverse_complement(X, p=1.0)
    X_mut = aug.random_mutation(X, rate=0.05)
    
    print(f"   Reverse complement applied: {X_rc.shape}")
    print(f"   Random mutations (5%): {X_mut.shape}")
    
    # =========================================================================
    # Example 5: BERT-style Masked Language Modeling
    # =========================================================================
    print("\n" + "-" * 60)
    print("5. BERT-style Masked LM Data")
    print("-" * 60)
    
    sequences = gen.generate(n=500, length=128, encoding="index")
    
    masked, labels = aug.mask_random(
        sequences,
        mask_rate=0.15,
        mask_value=4  # Use 4 as [MASK] token
    )
    
    n_masked = np.sum(labels != -100)
    print(f"   Sequences: {masked.shape}")
    print(f"   Masked positions: {n_masked} ({n_masked / np.prod(masked.shape) * 100:.1f}%)")
    print(f"   Mask token value: 4")
    print(f"   Labels shape: {labels.shape} (-100 for non-masked)")
    
    # =========================================================================
    # Example 6: PyTorch DataLoader
    # =========================================================================
    print("\n" + "-" * 60)
    print("6. PyTorch Integration")
    print("-" * 60)
    
    if HAS_TORCH:
        # Generate data
        X = gen.generate(n=1000, length=150, encoding="index")
        y = np.random.randint(0, 2, size=1000).astype(np.int64)
        
        # Create PyTorch dataset
        dataset = to_torch_dataset(X, y)
        
        # Create DataLoader
        loader = DataLoader(dataset, batch_size=32, shuffle=True)
        
        # Get a batch
        batch = next(iter(loader))
        X_batch, y_batch = batch
        
        print(f"   PyTorch Dataset: {len(dataset)} samples")
        print(f"   Batch shape: {tuple(X_batch.shape)}")
        print(f"   Labels shape: {tuple(y_batch.shape)}")
        print(f"   X dtype: {X_batch.dtype}")
        
        # Using SequenceDataset for on-the-fly one-hot encoding
        seq_dataset = SequenceDataset(
            X, y,
            encoding="onehot",
            num_classes=4
        )
        
        loader2 = DataLoader(seq_dataset, batch_size=32)
        X_onehot_batch, y_batch = next(iter(loader2))
        
        print(f"   One-hot batch shape: {tuple(X_onehot_batch.shape)}")
    else:
        print("   PyTorch not installed. Install with: pip install torch")
    
    # =========================================================================
    # Example 7: Multi-class Classification
    # =========================================================================
    print("\n" + "-" * 60)
    print("7. Multi-class Phylogenetic Classification")
    print("-" * 60)
    
    dataset = get_benchmark(
        "phylogenetic_clustering_benchmark",
        n_families=5,
        sequences_per_family=100,
        sequence_length=300,
        seed=42
    )
    
    print(f"   Families: {dataset.metadata['n_families']}")
    print(f"   Sequences per family: {dataset.n_samples // dataset.metadata['n_families']}")
    print(f"   Within-family divergence: {dataset.metadata['within_divergence']}")
    print(f"   Between-family divergence: {dataset.metadata['between_divergence']}")
    
    # Check class balance
    unique, counts = np.unique(dataset.labels, return_counts=True)
    print(f"   Class distribution: {dict(zip(unique, counts))}")
    
    print("\n" + "=" * 60)
    print("All ML examples completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()

