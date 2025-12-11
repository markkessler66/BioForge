"""
BioForge Quick Start Example

This script demonstrates the core functionality of BioForge.
"""

import numpy as np
from bioforge import DNAGenerator, ProteinGenerator
from bioforge.models import HKY85
from bioforge.io import write_fasta, to_numpy


def main():
    print("🧬 BioForge Quick Start\n")
    
    # ===================
    # DNA Generation
    # ===================
    print("=" * 50)
    print("1. DNA Sequence Generation")
    print("=" * 50)
    
    # Create a generator with specific GC content
    gen = DNAGenerator(gc_content=0.5, seed=42)
    
    # Generate sequences in different formats
    index_seqs = gen.generate(n=1000, length=150, encoding="index")
    print(f"   Index encoded: {index_seqs.shape}")
    
    onehot_seqs = gen.generate(n=1000, length=150, encoding="onehot")
    print(f"   One-hot encoded: {onehot_seqs.shape}")
    
    string_seqs = gen.generate(n=5, length=50, encoding="string")
    print(f"   String sequences:")
    for i, seq in enumerate(string_seqs[:3]):
        print(f"      {i+1}: {seq}")
    
    # Verify GC content
    gc_observed = np.mean((index_seqs == 1) | (index_seqs == 2))
    print(f"   Observed GC content: {gc_observed:.3f}")
    
    # ===================
    # Mutations
    # ===================
    print("\n" + "=" * 50)
    print("2. Applying Mutations")
    print("=" * 50)
    
    original = gen.generate(n=10, length=100, encoding="index")
    mutated, positions = gen.mutate(original, mutation_rate=0.05, return_positions=True)
    
    total_mutations = sum(len(p) for p in positions)
    print(f"   Original sequences: {original.shape}")
    print(f"   Mutation rate: 5%")
    print(f"   Total mutations introduced: {total_mutations}")
    print(f"   Expected mutations: ~{int(10 * 100 * 0.05)}")
    
    # ===================
    # Protein Generation
    # ===================
    print("\n" + "=" * 50)
    print("3. Protein Sequence Generation")
    print("=" * 50)
    
    prot_gen = ProteinGenerator(seed=42)
    proteins = prot_gen.generate(n=100, length=200, encoding="string")
    print(f"   Generated {len(proteins)} protein sequences")
    print(f"   Example: {proteins[0][:50]}...")
    
    # Generate hydrophobic proteins
    hydrophobic = prot_gen.generate_with_properties(
        n=100, length=200, target_hydrophobicity=2.0, encoding="string"
    )
    print(f"   Hydrophobic example: {hydrophobic[0][:50]}...")
    
    # ===================
    # Evolutionary Simulation
    # ===================
    print("\n" + "=" * 50)
    print("4. Evolutionary Simulation (HKY85 Model)")
    print("=" * 50)
    
    # Create ancestor
    ancestor = gen.generate(n=1, length=500, encoding="index")[0]
    
    # Evolve with HKY85 model
    model = HKY85(kappa=2.0, base_frequencies=[0.3, 0.2, 0.2, 0.3], seed=42)
    
    # Simulate at different branch lengths
    for branch_len in [0.01, 0.1, 0.5]:
        descendant = model.evolve_sequence(ancestor, branch_length=branch_len)
        pct_diff = 100 * np.mean(ancestor != descendant)
        print(f"   Branch length {branch_len}: {pct_diff:.1f}% sequence divergence")
    
    # ===================
    # ML-Ready Export
    # ===================
    print("\n" + "=" * 50)
    print("5. ML-Ready Export")
    print("=" * 50)
    
    # Generate training data
    sequences = gen.generate(n=5000, length=150, encoding="index")
    labels = np.random.randint(0, 2, size=5000)  # Binary labels
    
    # Save to files (commented out to avoid creating files)
    # write_fasta(sequences, "training_data.fa", sequence_type="dna")
    # to_numpy(sequences, "training_data.npz", labels=labels)
    
    print(f"   Training data shape: {sequences.shape}")
    print(f"   Labels shape: {labels.shape}")
    print("   Ready for PyTorch/TensorFlow!")
    
    print("\n✅ BioForge demo complete!")


if __name__ == "__main__":
    main()
