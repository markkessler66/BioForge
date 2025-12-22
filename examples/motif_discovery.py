"""
BioForge Motif Discovery Example

Demonstrates motif insertion and discovery data generation:
- Creating custom motifs from PWMs
- Inserting motifs with known positions
- Generating training data for motif finders
"""

import numpy as np
from bioforge import DNAGenerator
from bioforge.generators import (
    Motif,
    MotifInserter,
    tata_box,
    e_box,
    sp1_site,
    kozak_sequence,
    polya_signal,
)


def main():
    print("=" * 60)
    print("BioForge Motif Discovery Examples")
    print("=" * 60)
    
    # =========================================================================
    # Example 1: Common Biological Motifs
    # =========================================================================
    print("\n" + "-" * 60)
    print("1. Common Biological Motifs")
    print("-" * 60)
    
    motifs = {
        "TATA box": tata_box(seed=42),
        "E-box": e_box(seed=42),
        "Sp1 site": sp1_site(seed=42),
        "Kozak": kozak_sequence(seed=42),
        "Poly-A signal": polya_signal(seed=42),
    }
    
    for name, motif in motifs.items():
        print(f"   {name}: {motif.consensus} (length {motif.length})")
    
    # =========================================================================
    # Example 2: Creating Custom Motifs
    # =========================================================================
    print("\n" + "-" * 60)
    print("2. Custom Motif Creation")
    print("-" * 60)
    
    # From consensus sequence
    custom1 = Motif.from_consensus("GATAAG", name="GATA_motif", seed=42)
    print(f"   From consensus 'GATAAG': {custom1.consensus}")
    
    # From consensus with IUPAC codes
    custom2 = Motif.from_consensus("CANNTG", name="E_box_flexible", seed=42)
    print(f"   From IUPAC 'CANNTG': length {custom2.length}")
    
    # From PWM
    pwm = np.array([
        [0.8, 0.1, 0.05, 0.05],  # Strong A
        [0.1, 0.8, 0.05, 0.05],  # Strong C
        [0.25, 0.25, 0.25, 0.25],  # Any
        [0.05, 0.05, 0.8, 0.1],  # Strong G
        [0.05, 0.05, 0.1, 0.8],  # Strong T
    ])
    custom3 = Motif.from_pwm(pwm, name="custom_pwm", seed=42)
    print(f"   From PWM: {custom3.consensus}")
    
    # From observed instances
    instances = ["GATAAG", "GATAAT", "GATAAC", "GATAAG", "GATCAG"]
    custom4 = Motif.from_instances(instances, name="learned_gata", seed=42)
    print(f"   From instances: {custom4.consensus}")
    
    # =========================================================================
    # Example 3: Sampling Motif Variants
    # =========================================================================
    print("\n" + "-" * 60)
    print("3. Sampling Motif Variants")
    print("-" * 60)
    
    e_box_motif = e_box(seed=42)
    print(f"   E-box consensus: {e_box_motif.consensus}")
    
    # Sample variants
    variants = e_box_motif.sample_string(n=10)
    print(f"   Sampled variants:")
    for i, v in enumerate(variants):
        score = e_box_motif.score(e_box_motif.sample(1)[0])
        print(f"     {i+1}. {v}")
    
    # =========================================================================
    # Example 4: Inserting Motifs into Sequences
    # =========================================================================
    print("\n" + "-" * 60)
    print("4. Motif Insertion")
    print("-" * 60)
    
    # Generate background
    gen = DNAGenerator(gc_content=0.5, seed=42)
    sequences = gen.generate(n=100, length=200, encoding="index")
    
    # Insert motifs
    inserter = MotifInserter(seed=42)
    inserter.add_motif(tata_box(seed=42), frequency=0.5)  # 50% of sequences
    
    result = inserter.insert(sequences, position="center")
    
    print(f"   Total sequences: {result.n_sequences}")
    print(f"   With motif: {result.n_positive}")
    print(f"   Without motif: {result.n_negative}")
    
    # Show some examples
    print(f"\n   Example insertions:")
    for i in range(min(5, result.n_positive)):
        if result.positions[i]:
            pos = result.positions[i][0]
            print(f"     Seq {i}: {pos.motif_name} at position {pos.position}, strand {pos.strand}")
    
    # =========================================================================
    # Example 5: Multiple Motifs per Sequence
    # =========================================================================
    print("\n" + "-" * 60)
    print("5. Multiple Motifs per Sequence")
    print("-" * 60)
    
    sequences = gen.generate(n=50, length=500, encoding="index")
    
    inserter = MotifInserter(seed=42)
    inserter.add_motif(tata_box(seed=42), frequency=1.0)
    inserter.add_motif(e_box(seed=43), frequency=1.0)
    inserter.add_motif(sp1_site(seed=44), frequency=1.0)
    
    result = inserter.insert_multiple(
        sequences,
        n_instances=(2, 5),  # 2-5 motifs per sequence
        min_spacing=20
    )
    
    # Count motifs per sequence
    motif_counts = [len(pos) for pos in result.positions]
    print(f"   Average motifs per sequence: {np.mean(motif_counts):.1f}")
    print(f"   Range: {min(motif_counts)} - {max(motif_counts)}")
    
    # Breakdown by motif type
    motif_type_counts = {}
    for positions in result.positions:
        for pos in positions:
            motif_type_counts[pos.motif_name] = motif_type_counts.get(pos.motif_name, 0) + 1
    
    print(f"   Motif type distribution:")
    for name, count in sorted(motif_type_counts.items()):
        print(f"     {name}: {count}")
    
    # =========================================================================
    # Example 6: Training Data for Motif Finder
    # =========================================================================
    print("\n" + "-" * 60)
    print("6. Training Data Generation")
    print("-" * 60)
    
    # Generate large dataset
    sequences = gen.generate(n=10000, length=200, encoding="index")
    
    # Create target motif
    target_motif = Motif.from_consensus(
        "CACGTG",  # A common E-box variant
        name="target",
        match_prob=0.9,
        seed=42
    )
    
    inserter = MotifInserter(seed=42)
    inserter.add_motif(target_motif, frequency=0.5)
    
    result = inserter.insert(sequences, position="random")
    
    # Convert to position-level labels for sequence labeling task
    position_labels = np.zeros((len(sequences), 200), dtype=np.int32)
    for i, positions in enumerate(result.positions):
        for pos in positions:
            start = pos.position
            end = start + target_motif.length
            position_labels[i, start:end] = 1
    
    n_positive_positions = np.sum(position_labels)
    total_positions = np.prod(position_labels.shape)
    
    print(f"   Sequences: {len(sequences)}")
    print(f"   Positive sequences: {result.n_positive}")
    print(f"   Negative sequences: {result.n_negative}")
    print(f"   Position-level labels: {position_labels.shape}")
    print(f"   Positive positions: {n_positive_positions} ({100*n_positive_positions/total_positions:.2f}%)")
    
    # =========================================================================
    # Example 7: Reverse Complement Handling
    # =========================================================================
    print("\n" + "-" * 60)
    print("7. Strand-aware Motif Insertion")
    print("-" * 60)
    
    sequences = gen.generate(n=100, length=200, encoding="index")
    
    motif = tata_box(seed=42)
    motif_rc = motif.reverse_complement()
    
    print(f"   Original TATA: {motif.consensus}")
    print(f"   Rev. comp.: {motif_rc.consensus}")
    
    inserter = MotifInserter(seed=42)
    inserter.add_motif(motif, frequency=0.5, allow_reverse_complement=True)
    
    result = inserter.insert(sequences)
    
    # Count strands
    plus_strand = sum(1 for positions in result.positions 
                     for pos in positions if pos.strand == "+")
    minus_strand = sum(1 for positions in result.positions 
                      for pos in positions if pos.strand == "-")
    
    print(f"   Insertions on + strand: {plus_strand}")
    print(f"   Insertions on - strand: {minus_strand}")
    
    print("\n" + "=" * 60)
    print("All motif discovery examples completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()

