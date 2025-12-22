"""
Structural variant simulation for large-scale genomic rearrangements.

Implements:
- Inversions
- Translocations
- Large deletions
- Large insertions/duplications
- Copy number variations (CNV)
"""

import numpy as np
from typing import Optional, List, Tuple, Dict, Literal, Union
from dataclasses import dataclass, field
from enum import Enum


class SVType(Enum):
    """Types of structural variants."""
    INVERSION = "INV"
    DELETION = "DEL"
    DUPLICATION = "DUP"
    INSERTION = "INS"
    TRANSLOCATION = "TRA"
    TANDEM_DUPLICATION = "DUP:TANDEM"
    DISPERSED_DUPLICATION = "DUP:DISPERSED"
    CNV = "CNV"


@dataclass
class StructuralVariant:
    """Record of a structural variant event."""
    sv_type: SVType
    chromosome: int = 0  # For multi-chromosome simulations
    start: int = 0
    end: int = 0
    length: int = 0
    
    # For translocations
    target_chromosome: Optional[int] = None
    target_position: Optional[int] = None
    
    # For duplications
    copy_number: int = 1
    
    # For insertions
    inserted_sequence: Optional[np.ndarray] = None
    
    def __str__(self) -> str:
        if self.sv_type == SVType.TRANSLOCATION:
            return f"{self.sv_type.value}:chr{self.chromosome}:{self.start}-{self.end}->chr{self.target_chromosome}:{self.target_position}"
        return f"{self.sv_type.value}:chr{self.chromosome}:{self.start}-{self.end}"


@dataclass
class SVResult:
    """Result of structural variant simulation."""
    sequence: np.ndarray
    events: List[StructuralVariant]
    
    # Mapping from new positions to original positions (for tracking)
    position_map: Optional[np.ndarray] = None
    
    @property
    def n_events(self) -> int:
        return len(self.events)
    
    def get_events_by_type(self, sv_type: SVType) -> List[StructuralVariant]:
        """Get all events of a specific type."""
        return [e for e in self.events if e.sv_type == sv_type]


class StructuralVariantModel:
    """
    Simulate structural variants in sequences.
    
    Models large-scale genomic rearrangements including inversions,
    deletions, duplications, and translocations.
    
    Example
    -------
    >>> from bioforge import DNAGenerator
    >>> from bioforge.models import StructuralVariantModel
    >>> 
    >>> gen = DNAGenerator(seed=42)
    >>> sequence = gen.generate(n=1, length=10000, encoding="index")[0]
    >>> 
    >>> model = StructuralVariantModel(seed=42)
    >>> 
    >>> # Apply random inversions
    >>> result = model.invert(sequence, n_inversions=3, min_length=100, max_length=500)
    >>> print(f"Applied {result.n_events} inversions")
    >>> 
    >>> # Apply multiple SV types
    >>> result = model.apply_random_svs(
    ...     sequence,
    ...     n_inversions=2,
    ...     n_deletions=2,
    ...     n_duplications=1
    ... )
    """
    
    def __init__(
        self,
        seed: Optional[int] = None
    ):
        """
        Initialize SV model.
        
        Parameters
        ----------
        seed : int, optional
            Random seed.
        """
        self._rng = np.random.default_rng(seed)
    
    def invert(
        self,
        sequence: np.ndarray,
        n_inversions: int = 1,
        min_length: int = 50,
        max_length: int = 1000,
        positions: Optional[List[Tuple[int, int]]] = None
    ) -> SVResult:
        """
        Apply inversions to sequence.
        
        An inversion reverses a segment and takes its complement.
        
        Parameters
        ----------
        sequence : np.ndarray
            Input sequence (index encoded).
        n_inversions : int
            Number of inversions to apply.
        min_length : int
            Minimum inversion length.
        max_length : int
            Maximum inversion length.
        positions : list of (start, end), optional
            Specific positions to invert. If provided, n_inversions is ignored.
            
        Returns
        -------
        SVResult
            Sequence with inversions and event records.
        """
        result = sequence.copy()
        events = []
        seq_len = len(sequence)
        
        max_length = min(max_length, seq_len // 2)
        
        if positions is None:
            positions = []
            for _ in range(n_inversions):
                length = self._rng.integers(min_length, max_length + 1)
                start = self._rng.integers(0, seq_len - length)
                positions.append((start, start + length))
        
        for start, end in positions:
            # Reverse the segment
            segment = result[start:end]
            
            # Complement: A<->T (0<->3), C<->G (1<->2)
            complement_map = np.array([3, 2, 1, 0], dtype=np.uint8)
            inverted = complement_map[segment[::-1]]
            
            result[start:end] = inverted
            
            events.append(StructuralVariant(
                sv_type=SVType.INVERSION,
                start=start,
                end=end,
                length=end - start
            ))
        
        return SVResult(sequence=result, events=events)
    
    def delete(
        self,
        sequence: np.ndarray,
        n_deletions: int = 1,
        min_length: int = 50,
        max_length: int = 500,
        positions: Optional[List[Tuple[int, int]]] = None
    ) -> SVResult:
        """
        Apply large deletions to sequence.
        
        Parameters
        ----------
        sequence : np.ndarray
            Input sequence.
        n_deletions : int
            Number of deletions.
        min_length : int
            Minimum deletion length.
        max_length : int
            Maximum deletion length.
        positions : list of (start, end), optional
            Specific deletion positions.
            
        Returns
        -------
        SVResult
            Shortened sequence with deletion records.
        """
        events = []
        seq_len = len(sequence)
        
        max_length = min(max_length, seq_len // 2)
        
        if positions is None:
            positions = []
            for _ in range(n_deletions):
                length = self._rng.integers(min_length, max_length + 1)
                start = self._rng.integers(0, seq_len - length)
                positions.append((start, start + length))
        
        # Sort positions in reverse order to delete from end first
        positions = sorted(positions, key=lambda x: x[0], reverse=True)
        
        # Build position map
        result = sequence.copy()
        total_deleted = 0
        
        for start, end in positions:
            # Delete the segment
            result = np.concatenate([result[:start], result[end:]])
            
            events.append(StructuralVariant(
                sv_type=SVType.DELETION,
                start=start,
                end=end,
                length=end - start
            ))
            
            total_deleted += end - start
        
        return SVResult(sequence=result, events=events)
    
    def duplicate(
        self,
        sequence: np.ndarray,
        n_duplications: int = 1,
        min_length: int = 50,
        max_length: int = 500,
        dup_type: Literal["tandem", "dispersed"] = "tandem"
    ) -> SVResult:
        """
        Apply duplications to sequence.
        
        Parameters
        ----------
        sequence : np.ndarray
            Input sequence.
        n_duplications : int
            Number of duplications.
        min_length : int
            Minimum duplicated segment length.
        max_length : int
            Maximum duplicated segment length.
        dup_type : str
            "tandem" (adjacent copy) or "dispersed" (random insertion point).
            
        Returns
        -------
        SVResult
            Lengthened sequence with duplication records.
        """
        result = sequence.copy()
        events = []
        
        for _ in range(n_duplications):
            seq_len = len(result)
            max_len = min(max_length, seq_len // 4)
            
            # Source region
            length = self._rng.integers(min_length, max_len + 1)
            source_start = self._rng.integers(0, seq_len - length)
            source_end = source_start + length
            
            segment = result[source_start:source_end].copy()
            
            if dup_type == "tandem":
                # Insert copy immediately after source
                insert_pos = source_end
                sv_type = SVType.TANDEM_DUPLICATION
            else:
                # Insert at random position
                insert_pos = self._rng.integers(0, seq_len + 1)
                sv_type = SVType.DISPERSED_DUPLICATION
            
            result = np.concatenate([
                result[:insert_pos],
                segment,
                result[insert_pos:]
            ])
            
            events.append(StructuralVariant(
                sv_type=sv_type,
                start=source_start,
                end=source_end,
                length=length,
                target_position=insert_pos,
                copy_number=2
            ))
        
        return SVResult(sequence=result, events=events)
    
    def insert(
        self,
        sequence: np.ndarray,
        n_insertions: int = 1,
        min_length: int = 50,
        max_length: int = 500,
        gc_content: float = 0.5
    ) -> SVResult:
        """
        Insert random sequences.
        
        Parameters
        ----------
        sequence : np.ndarray
            Input sequence.
        n_insertions : int
            Number of insertions.
        min_length : int
            Minimum insert length.
        max_length : int
            Maximum insert length.
        gc_content : float
            GC content of inserted sequence.
            
        Returns
        -------
        SVResult
            Lengthened sequence with insertion records.
        """
        result = sequence.copy()
        events = []
        
        # Calculate base probabilities from GC content
        at_each = (1 - gc_content) / 2
        gc_each = gc_content / 2
        probs = np.array([at_each, gc_each, gc_each, at_each])
        
        for _ in range(n_insertions):
            seq_len = len(result)
            
            length = self._rng.integers(min_length, max_length + 1)
            position = self._rng.integers(0, seq_len + 1)
            
            # Generate random insert
            insert = self._rng.choice(4, size=length, p=probs).astype(np.uint8)
            
            result = np.concatenate([
                result[:position],
                insert,
                result[position:]
            ])
            
            events.append(StructuralVariant(
                sv_type=SVType.INSERTION,
                start=position,
                end=position,
                length=length,
                inserted_sequence=insert
            ))
        
        return SVResult(sequence=result, events=events)
    
    def translocate(
        self,
        sequences: List[np.ndarray],
        n_translocations: int = 1,
        min_length: int = 100,
        max_length: int = 1000,
        balanced: bool = True
    ) -> Tuple[List[np.ndarray], List[StructuralVariant]]:
        """
        Apply translocations between chromosomes.
        
        Parameters
        ----------
        sequences : list of np.ndarray
            List of chromosome sequences.
        n_translocations : int
            Number of translocations.
        min_length : int
            Minimum translocated segment length.
        max_length : int
            Maximum length.
        balanced : bool
            If True, exchange segments (balanced translocation).
            If False, move segment (unbalanced).
            
        Returns
        -------
        sequences : list of np.ndarray
            Modified chromosome sequences.
        events : list of StructuralVariant
            Translocation records.
        """
        if len(sequences) < 2:
            raise ValueError("Need at least 2 chromosomes for translocation")
        
        results = [seq.copy() for seq in sequences]
        events = []
        
        for _ in range(n_translocations):
            # Choose two chromosomes
            chr1, chr2 = self._rng.choice(len(sequences), size=2, replace=False)
            
            seq1_len = len(results[chr1])
            seq2_len = len(results[chr2])
            
            # Choose segment from chr1
            max_len1 = min(max_length, seq1_len // 4)
            if max_len1 < min_length:
                continue
            
            length1 = self._rng.integers(min_length, max_len1 + 1)
            start1 = self._rng.integers(0, seq1_len - length1)
            end1 = start1 + length1
            
            segment1 = results[chr1][start1:end1].copy()
            
            if balanced:
                # Choose segment from chr2 to exchange
                max_len2 = min(max_length, seq2_len // 4)
                if max_len2 < min_length:
                    continue
                
                length2 = self._rng.integers(min_length, max_len2 + 1)
                start2 = self._rng.integers(0, seq2_len - length2)
                end2 = start2 + length2
                
                segment2 = results[chr2][start2:end2].copy()
                
                # Swap segments
                results[chr1] = np.concatenate([
                    results[chr1][:start1],
                    segment2,
                    results[chr1][end1:]
                ])
                
                results[chr2] = np.concatenate([
                    results[chr2][:start2],
                    segment1,
                    results[chr2][end2:]
                ])
                
                events.append(StructuralVariant(
                    sv_type=SVType.TRANSLOCATION,
                    chromosome=chr1,
                    start=start1,
                    end=end1,
                    length=length1,
                    target_chromosome=chr2,
                    target_position=start2
                ))
                
                events.append(StructuralVariant(
                    sv_type=SVType.TRANSLOCATION,
                    chromosome=chr2,
                    start=start2,
                    end=end2,
                    length=length2,
                    target_chromosome=chr1,
                    target_position=start1
                ))
            else:
                # Unbalanced: move segment
                insert_pos = self._rng.integers(0, seq2_len + 1)
                
                results[chr1] = np.concatenate([
                    results[chr1][:start1],
                    results[chr1][end1:]
                ])
                
                results[chr2] = np.concatenate([
                    results[chr2][:insert_pos],
                    segment1,
                    results[chr2][insert_pos:]
                ])
                
                events.append(StructuralVariant(
                    sv_type=SVType.TRANSLOCATION,
                    chromosome=chr1,
                    start=start1,
                    end=end1,
                    length=length1,
                    target_chromosome=chr2,
                    target_position=insert_pos
                ))
        
        return results, events
    
    def apply_cnv(
        self,
        sequence: np.ndarray,
        n_cnvs: int = 1,
        min_length: int = 100,
        max_length: int = 2000,
        min_copies: int = 0,
        max_copies: int = 4
    ) -> SVResult:
        """
        Apply copy number variations.
        
        Parameters
        ----------
        sequence : np.ndarray
            Input sequence.
        n_cnvs : int
            Number of CNV regions.
        min_length : int
            Minimum CNV region length.
        max_length : int
            Maximum length.
        min_copies : int
            Minimum copy number (0 = deletion).
        max_copies : int
            Maximum copy number.
            
        Returns
        -------
        SVResult
            Modified sequence with CNV records.
        """
        result = sequence.copy()
        events = []
        
        # Process from end to preserve indices
        cnv_regions = []
        for _ in range(n_cnvs):
            seq_len = len(sequence)
            max_len = min(max_length, seq_len // (n_cnvs * 2))
            
            if max_len < min_length:
                continue
            
            length = self._rng.integers(min_length, max_len + 1)
            start = self._rng.integers(0, seq_len - length)
            copies = self._rng.integers(min_copies, max_copies + 1)
            
            cnv_regions.append((start, start + length, copies))
        
        # Sort by position, descending
        cnv_regions.sort(key=lambda x: x[0], reverse=True)
        
        for start, end, copies in cnv_regions:
            segment = result[start:end].copy()
            
            if copies == 0:
                # Deletion
                result = np.concatenate([result[:start], result[end:]])
            else:
                # Duplication/amplification
                replacement = np.tile(segment, copies)
                result = np.concatenate([
                    result[:start],
                    replacement,
                    result[end:]
                ])
            
            events.append(StructuralVariant(
                sv_type=SVType.CNV,
                start=start,
                end=end,
                length=end - start,
                copy_number=copies
            ))
        
        return SVResult(sequence=result, events=events)
    
    def apply_random_svs(
        self,
        sequence: np.ndarray,
        n_inversions: int = 0,
        n_deletions: int = 0,
        n_duplications: int = 0,
        n_insertions: int = 0,
        min_length: int = 50,
        max_length: int = 500
    ) -> SVResult:
        """
        Apply multiple random structural variants.
        
        Parameters
        ----------
        sequence : np.ndarray
            Input sequence.
        n_inversions, n_deletions, n_duplications, n_insertions : int
            Number of each type of SV to apply.
        min_length, max_length : int
            Length range for SVs.
            
        Returns
        -------
        SVResult
            Modified sequence with all SV records.
        """
        all_events = []
        result = sequence.copy()
        
        # Apply in order: inversions first (don't change length), then length-changing
        if n_inversions > 0:
            inv_result = self.invert(result, n_inversions, min_length, max_length)
            result = inv_result.sequence
            all_events.extend(inv_result.events)
        
        if n_deletions > 0:
            del_result = self.delete(result, n_deletions, min_length, max_length)
            result = del_result.sequence
            all_events.extend(del_result.events)
        
        if n_duplications > 0:
            dup_result = self.duplicate(result, n_duplications, min_length, max_length)
            result = dup_result.sequence
            all_events.extend(dup_result.events)
        
        if n_insertions > 0:
            ins_result = self.insert(result, n_insertions, min_length, max_length)
            result = ins_result.sequence
            all_events.extend(ins_result.events)
        
        return SVResult(sequence=result, events=all_events)


def reverse_complement(sequence: np.ndarray) -> np.ndarray:
    """
    Get reverse complement of a DNA sequence.
    
    Parameters
    ----------
    sequence : np.ndarray
        DNA sequence in index encoding (0=A, 1=C, 2=G, 3=T).
        
    Returns
    -------
    np.ndarray
        Reverse complement.
    """
    complement_map = np.array([3, 2, 1, 0], dtype=np.uint8)
    return complement_map[sequence[::-1]]

