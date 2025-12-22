"""
BioForge Advanced Pipeline Example

Demonstrates the full simulation pipeline with evolutionary models,
noise, and ML-ready output.
"""

import numpy as np
from bioforge import (
    SimulationPipeline,
    DNAGenerator,
    phylogenetic_benchmark,
    sequencing_simulation,
)
from bioforge.models import HKY85, GammaRates, IndelModel, TreeGenerator
from bioforge.io import write_fasta, write_fastq, to_hdf5, generate_quality_scores


def main():
    print("=" * 60)
    print("BioForge Advanced Pipeline Examples")
    print("=" * 60)
    
    # =========================================================================
    # Example 1: Phylogenetic Evolution Pipeline
    # =========================================================================
    print("\n" + "-" * 60)
    print("1. Phylogenetic Evolution Pipeline")
    print("-" * 60)
    
    pipeline = (
        SimulationPipeline(seed=42)
        .generate(n=100, length=500, gc_content=0.45)
        .evolve(
            HKY85(kappa=2.0, base_frequencies=[0.3, 0.2, 0.2, 0.3]),
            branch_length=0.1,
            track_mutations=True
        )
        .with_rate_variation(GammaRates(alpha=0.5, n_categories=4))
    )
    
    result = pipeline.run()
    
    print(f"   Generated {result.n_sequences} evolved sequences")
    print(f"   Sequence length: {result.sequence_length}")
    
    # Calculate divergence
    if result.ancestral is not None and result.mutation_positions is not None:
        avg_mutations = np.mean([len(pos) for pos in result.mutation_positions])
        divergence = avg_mutations / result.sequence_length
        print(f"   Average divergence: {divergence:.3f} ({avg_mutations:.1f} mutations)")
    
    # =========================================================================
    # Example 2: Realistic Sequencing Simulation
    # =========================================================================
    print("\n" + "-" * 60)
    print("2. Realistic Sequencing with Errors")
    print("-" * 60)
    
    pipeline = (
        SimulationPipeline(seed=42)
        .generate(n=1000, length=150, gc_content=0.5)
        .evolve(HKY85(kappa=2.0), branch_length=0.05)
        .with_indels(insertion_rate=0.001, deletion_rate=0.001, mean_length=2.0)
        .add_noise(platform="illumina", error_rate=1.0, missing_rate=0.01)
    )
    
    result = pipeline.run()
    
    print(f"   Generated {result.n_sequences} sequences")
    print(f"   Pipeline stages: {len(result.stage_history)}")
    
    for i, stage in enumerate(result.stage_history):
        print(f"     {i+1}. {stage.stage.value}")
    
    # =========================================================================
    # Example 3: Tree-based Evolution
    # =========================================================================
    print("\n" + "-" * 60)
    print("3. Evolution Along Random Tree")
    print("-" * 60)
    
    # Generate random tree
    tree_gen = TreeGenerator(seed=42)
    tree = tree_gen.coalescent(n_tips=10, Ne=10000)
    
    print(f"   Generated coalescent tree with {tree.n_tips} tips")
    print(f"   Tree height: {tree.height:.2f}")
    print(f"   Total branch length: {tree.total_branch_length:.2f}")
    
    # Generate ancestral sequence and evolve along tree
    gen = DNAGenerator(gc_content=0.5, seed=42)
    ancestor = gen.generate(n=1, length=500, encoding="index")[0]
    
    model = HKY85(kappa=2.0, seed=42)
    tip_sequences = model.simulate_along_tree(ancestor, tree.to_dict())
    
    print(f"   Simulated {len(tip_sequences)} sequences along tree")
    print(f"   Newick: {tree.to_newick()[:80]}...")
    
    # =========================================================================
    # Example 4: Pre-built Pipelines
    # =========================================================================
    print("\n" + "-" * 60)
    print("4. Pre-built Pipeline Templates")
    print("-" * 60)
    
    # Phylogenetic benchmark
    result1 = phylogenetic_benchmark(
        n_sequences=100,
        sequence_length=300,
        divergence=0.15,
        seed=42
    ).run()
    
    print(f"   Phylogenetic benchmark: {result1.n_sequences} sequences")
    
    # Sequencing simulation
    result2 = sequencing_simulation(
        n_sequences=1000,
        sequence_length=150,
        platform="illumina",
        seed=42
    ).run()
    
    print(f"   Sequencing simulation: {result2.n_sequences} sequences")
    
    # =========================================================================
    # Example 5: Export to Multiple Formats
    # =========================================================================
    print("\n" + "-" * 60)
    print("5. Export to ML-ready Formats")
    print("-" * 60)
    
    # Generate dataset with labels
    pipeline = (
        SimulationPipeline(seed=42)
        .generate(n=500, length=200, gc_content=0.5)
        .evolve(HKY85(kappa=2.0), branch_length=0.1)
    )
    
    result = pipeline.run_with_labels()
    
    # Create binary labels (mutated vs highly mutated)
    mutation_counts = result.labels
    median_mutations = np.median(mutation_counts)
    binary_labels = (mutation_counts > median_mutations).astype(np.int32)
    
    print(f"   Dataset: {result.n_sequences} sequences")
    print(f"   Labels: {np.sum(binary_labels == 0)} low-mutation, {np.sum(binary_labels == 1)} high-mutation")
    
    # Would save to files (commented to avoid file creation):
    # write_fasta(result.sequences, "evolved_sequences.fa", sequence_type="dna")
    # 
    # quality = generate_quality_scores(result.n_sequences, result.sequence_length)
    # write_fastq(result.sequences, "evolved_reads.fq", quality_scores=quality)
    # 
    # to_hdf5(result.sequences, "dataset.h5", labels=binary_labels)
    
    print("   (Export commands shown but not executed)")
    
    # =========================================================================
    # Example 6: Custom Pipeline Stage
    # =========================================================================
    print("\n" + "-" * 60)
    print("6. Custom Pipeline Stage")
    print("-" * 60)
    
    def gc_filter(sequences):
        """Filter to keep only high-GC sequences."""
        gc_content = np.mean((sequences == 1) | (sequences == 2), axis=1)
        return sequences[gc_content > 0.5]
    
    pipeline = (
        SimulationPipeline(seed=42)
        .generate(n=1000, length=100, gc_content=0.5)
        .add_stage(gc_filter, name="gc_filter")
    )
    
    result = pipeline.run()
    
    actual_gc = np.mean((result.sequences == 1) | (result.sequences == 2))
    print(f"   Started with 1000 sequences")
    print(f"   After GC filter: {result.n_sequences} sequences")
    print(f"   Average GC content: {actual_gc:.3f}")
    
    print("\n" + "=" * 60)
    print("All examples completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()

