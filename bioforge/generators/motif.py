"""
Motif insertion utilities for creating sequences with known binding sites.

Useful for training and benchmarking motif discovery algorithms.
"""

import numpy as np
from typing import Optional, List, Dict, Union, Tuple, Literal
from dataclasses import dataclass, field

try:
    import cupy as cp
    HAS_CUDA = True
except ImportError:
    HAS_CUDA = False


@dataclass
class MotifInstance:
    """Record of a motif insertion."""
    motif_name: str
    position: int
    strand: Literal["+", "-"]
    sequence: np.ndarray
    score: Optional[float] = None


@dataclass
class MotifInsertionResult:
    """Result of motif insertion into sequences."""
    sequences: np.ndarray
    labels: np.ndarray  # 1 = has motif, 0 = no motif
    positions: List[List[MotifInstance]]  # Per-sequence motif instances
    
    @property
    def n_sequences(self) -> int:
        return len(self.sequences)
    
    @property
    def n_positive(self) -> int:
        return int(self.labels.sum())
    
    @property
    def n_negative(self) -> int:
        return int((1 - self.labels).sum())


class Motif:
    """
    Representation of a sequence motif (binding site).
    
    Supports:
    - Consensus sequences with IUPAC codes
    - Position Weight Matrices (PWMs)
    - Sampling variants from PWM
    
    Example
    -------
    >>> # From consensus
    >>> motif = Motif.from_consensus("TATAAA", name="TATA_box")
    >>> 
    >>> # From PWM
    >>> pwm = np.array([
    ...     [0.7, 0.1, 0.1, 0.1],  # Position 1: mostly A
    ...     [0.1, 0.7, 0.1, 0.1],  # Position 2: mostly C
    ...     # ...
    ... ])
    >>> motif = Motif.from_pwm(pwm, name="my_motif")
    >>> 
    >>> # Sample instances
    >>> instances = motif.sample(n=100)
    """
    
    NUCLEOTIDES = np.array(['A', 'C', 'G', 'T'], dtype='U1')
    NUC_TO_IDX = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
    
    # IUPAC ambiguity codes
    IUPAC = {
        'A': [0], 'C': [1], 'G': [2], 'T': [3],
        'R': [0, 2],  # A or G (purine)
        'Y': [1, 3],  # C or T (pyrimidine)
        'S': [1, 2],  # C or G (strong)
        'W': [0, 3],  # A or T (weak)
        'K': [2, 3],  # G or T (keto)
        'M': [0, 1],  # A or C (amino)
        'B': [1, 2, 3],  # not A
        'D': [0, 2, 3],  # not C
        'H': [0, 1, 3],  # not G
        'V': [0, 1, 2],  # not T
        'N': [0, 1, 2, 3],  # any
    }
    
    def __init__(
        self,
        pwm: np.ndarray,
        name: str = "motif",
        seed: Optional[int] = None
    ):
        """
        Initialize motif from PWM.
        
        Parameters
        ----------
        pwm : np.ndarray
            Position weight matrix of shape (length, 4).
            Each row is [P(A), P(C), P(G), P(T)].
        name : str
            Motif name.
        seed : int, optional
            Random seed for sampling.
        """
        self.pwm = np.array(pwm, dtype=np.float64)
        self.name = name
        self._rng = np.random.default_rng(seed)
        
        # Normalize PWM rows
        row_sums = self.pwm.sum(axis=1, keepdims=True)
        self.pwm = self.pwm / row_sums
    
    @classmethod
    def from_consensus(
        cls,
        consensus: str,
        name: str = "motif",
        match_prob: float = 0.8,
        seed: Optional[int] = None
    ) -> "Motif":
        """
        Create motif from consensus sequence.
        
        Parameters
        ----------
        consensus : str
            Consensus sequence (IUPAC codes allowed).
        name : str
            Motif name.
        match_prob : float
            Probability of matching the consensus base (for degenerate codes).
        seed : int, optional
            Random seed.
            
        Returns
        -------
        Motif
            Motif object.
            
        Example
        -------
        >>> motif = Motif.from_consensus("TATAAA")
        >>> motif = Motif.from_consensus("GGYRCC")  # BamHI site with wobble
        """
        length = len(consensus)
        pwm = np.zeros((length, 4), dtype=np.float64)
        
        other_prob = (1 - match_prob) / 3
        
        for i, base in enumerate(consensus.upper()):
            if base in cls.IUPAC:
                matching = cls.IUPAC[base]
                n_matching = len(matching)
                
                if n_matching == 1:
                    # Exact match
                    pwm[i, matching[0]] = match_prob
                    for j in range(4):
                        if j not in matching:
                            pwm[i, j] = other_prob
                else:
                    # Degenerate code - equal prob for matching bases
                    match_each = match_prob / n_matching
                    non_match_prob = (1 - match_prob) / (4 - n_matching) if n_matching < 4 else 0
                    
                    for j in range(4):
                        if j in matching:
                            pwm[i, j] = match_each
                        else:
                            pwm[i, j] = non_match_prob
            else:
                raise ValueError(f"Unknown IUPAC code: {base}")
        
        return cls(pwm, name=name, seed=seed)
    
    @classmethod
    def from_pwm(
        cls,
        pwm: np.ndarray,
        name: str = "motif",
        seed: Optional[int] = None
    ) -> "Motif":
        """
        Create motif from position weight matrix.
        
        Parameters
        ----------
        pwm : np.ndarray
            PWM of shape (length, 4).
        name : str
            Motif name.
        seed : int, optional
            Random seed.
        """
        return cls(pwm, name=name, seed=seed)
    
    @classmethod
    def from_instances(
        cls,
        instances: List[str],
        name: str = "motif",
        pseudocount: float = 0.1,
        seed: Optional[int] = None
    ) -> "Motif":
        """
        Create motif from observed binding site instances.
        
        Parameters
        ----------
        instances : list of str
            List of observed binding site sequences.
        name : str
            Motif name.
        pseudocount : float
            Pseudocount for PWM estimation.
        seed : int, optional
            Random seed.
        """
        if not instances:
            raise ValueError("Need at least one instance")
        
        length = len(instances[0])
        counts = np.zeros((length, 4), dtype=np.float64) + pseudocount
        
        for seq in instances:
            if len(seq) != length:
                raise ValueError(f"Instance length mismatch: {len(seq)} != {length}")
            
            for i, base in enumerate(seq.upper()):
                if base in cls.NUC_TO_IDX:
                    counts[i, cls.NUC_TO_IDX[base]] += 1
        
        # Convert counts to probabilities
        pwm = counts / counts.sum(axis=1, keepdims=True)
        
        return cls(pwm, name=name, seed=seed)
    
    @property
    def length(self) -> int:
        """Motif length."""
        return len(self.pwm)
    
    @property
    def consensus(self) -> str:
        """Consensus sequence (most likely base at each position)."""
        return ''.join(self.NUCLEOTIDES[np.argmax(self.pwm, axis=1)])
    
    def sample(self, n: int = 1) -> np.ndarray:
        """
        Sample motif instances from PWM.
        
        Parameters
        ----------
        n : int
            Number of instances to sample.
            
        Returns
        -------
        instances : np.ndarray
            Sampled sequences of shape (n, length).
        """
        instances = np.zeros((n, self.length), dtype=np.uint8)
        
        for i in range(n):
            for j in range(self.length):
                instances[i, j] = self._rng.choice(4, p=self.pwm[j])
        
        return instances
    
    def sample_string(self, n: int = 1) -> List[str]:
        """Sample motif instances as strings."""
        indices = self.sample(n)
        return [''.join(self.NUCLEOTIDES[idx] for idx in seq) for seq in indices]
    
    def reverse_complement(self) -> "Motif":
        """
        Get reverse complement of motif.
        
        Returns
        -------
        Motif
            Reverse complement motif.
        """
        # Reverse the positions and swap A<->T, C<->G
        rc_pwm = self.pwm[::-1, [3, 2, 1, 0]]
        return Motif(rc_pwm, name=f"{self.name}_rc", seed=self._rng.integers(2**31))
    
    def score(self, sequence: np.ndarray) -> float:
        """
        Score a sequence against the motif.
        
        Uses log-likelihood ratio vs background.
        
        Parameters
        ----------
        sequence : np.ndarray
            Sequence of length equal to motif.
            
        Returns
        -------
        float
            Log-likelihood score.
        """
        if len(sequence) != self.length:
            raise ValueError(f"Sequence length {len(sequence)} != motif length {self.length}")
        
        # Simple log-odds score vs uniform background
        score = 0.0
        for i, base in enumerate(sequence):
            prob = self.pwm[i, base]
            score += np.log(prob / 0.25 + 1e-10)
        
        return score


class MotifInserter:
    """
    Insert motifs into sequences with known positions.
    
    Creates training data for motif discovery with ground truth labels.
    
    Example
    -------
    >>> from bioforge import DNAGenerator
    >>> from bioforge.generators import MotifInserter, Motif
    >>> 
    >>> # Create motif
    >>> tata_box = Motif.from_consensus("TATAAA", name="TATA_box")
    >>> 
    >>> # Create inserter
    >>> inserter = MotifInserter(seed=42)
    >>> inserter.add_motif(tata_box, frequency=0.3)
    >>> 
    >>> # Generate sequences with motifs
    >>> gen = DNAGenerator(gc_content=0.5, seed=42)
    >>> bg_sequences = gen.generate(n=1000, length=200, encoding="index")
    >>> 
    >>> result = inserter.insert(bg_sequences)
    >>> print(f"Positive: {result.n_positive}, Negative: {result.n_negative}")
    """
    
    def __init__(
        self,
        seed: Optional[int] = None
    ):
        """
        Initialize motif inserter.
        
        Parameters
        ----------
        seed : int, optional
            Random seed.
        """
        self._rng = np.random.default_rng(seed)
        self._motifs: List[Tuple[Motif, float, bool]] = []  # (motif, freq, allow_rc)
    
    def add_motif(
        self,
        motif: Motif,
        frequency: float = 0.5,
        allow_reverse_complement: bool = True
    ) -> "MotifInserter":
        """
        Add a motif to insert.
        
        Parameters
        ----------
        motif : Motif
            Motif to insert.
        frequency : float
            Fraction of sequences to contain this motif (0-1).
        allow_reverse_complement : bool
            Allow insertion on reverse strand.
            
        Returns
        -------
        self
            For method chaining.
        """
        if not 0 <= frequency <= 1:
            raise ValueError("frequency must be between 0 and 1")
        
        self._motifs.append((motif, frequency, allow_reverse_complement))
        return self
    
    def clear_motifs(self) -> "MotifInserter":
        """Remove all motifs."""
        self._motifs.clear()
        return self
    
    def insert(
        self,
        sequences: np.ndarray,
        position: Optional[str] = "random",
        min_spacing: int = 0
    ) -> MotifInsertionResult:
        """
        Insert motifs into sequences.
        
        Parameters
        ----------
        sequences : np.ndarray
            Background sequences of shape (n, length).
        position : str or int
            Where to insert motifs:
            - "random": Random position
            - "center": Center of sequence
            - "start": Near start
            - "end": Near end
            - int: Specific position
        min_spacing : int
            Minimum spacing between motif instances.
            
        Returns
        -------
        MotifInsertionResult
            Sequences with insertions and labels.
        """
        if len(self._motifs) == 0:
            raise ValueError("No motifs added. Call add_motif() first.")
        
        n_seqs, seq_length = sequences.shape
        result_seqs = sequences.copy()
        labels = np.zeros(n_seqs, dtype=np.int32)
        all_positions: List[List[MotifInstance]] = [[] for _ in range(n_seqs)]
        
        for motif, frequency, allow_rc in self._motifs:
            motif_len = motif.length
            
            if motif_len > seq_length:
                raise ValueError(f"Motif {motif.name} longer than sequences")
            
            # Determine which sequences get this motif
            insert_mask = self._rng.random(n_seqs) < frequency
            
            for i in np.where(insert_mask)[0]:
                # Check existing insertions for spacing
                existing_positions = [inst.position for inst in all_positions[i]]
                
                # Determine position
                if position == "random":
                    max_attempts = 100
                    for attempt in range(max_attempts):
                        pos = self._rng.integers(0, seq_length - motif_len + 1)
                        
                        # Check spacing
                        if min_spacing > 0 and existing_positions:
                            too_close = any(
                                abs(pos - ep) < min_spacing
                                for ep in existing_positions
                            )
                            if too_close:
                                continue
                        break
                    else:
                        continue  # Couldn't find valid position
                        
                elif position == "center":
                    pos = (seq_length - motif_len) // 2
                elif position == "start":
                    pos = self._rng.integers(0, min(50, seq_length - motif_len))
                elif position == "end":
                    pos = self._rng.integers(max(0, seq_length - motif_len - 50), 
                                            seq_length - motif_len + 1)
                elif isinstance(position, int):
                    pos = position
                else:
                    raise ValueError(f"Unknown position: {position}")
                
                # Decide strand
                if allow_rc and self._rng.random() < 0.5:
                    strand = "-"
                    instance = motif.reverse_complement().sample(1)[0]
                else:
                    strand = "+"
                    instance = motif.sample(1)[0]
                
                # Insert motif
                result_seqs[i, pos:pos + motif_len] = instance
                labels[i] = 1
                
                all_positions[i].append(MotifInstance(
                    motif_name=motif.name,
                    position=pos,
                    strand=strand,
                    sequence=instance,
                    score=motif.score(instance)
                ))
        
        return MotifInsertionResult(
            sequences=result_seqs,
            labels=labels,
            positions=all_positions
        )
    
    def insert_multiple(
        self,
        sequences: np.ndarray,
        n_instances: Union[int, Tuple[int, int]] = 1,
        min_spacing: int = 10
    ) -> MotifInsertionResult:
        """
        Insert multiple motif instances per sequence.
        
        Parameters
        ----------
        sequences : np.ndarray
            Background sequences.
        n_instances : int or tuple
            Number of instances per sequence.
            If tuple (min, max), sample uniformly.
        min_spacing : int
            Minimum spacing between instances.
            
        Returns
        -------
        MotifInsertionResult
            Result with multiple insertions per sequence.
        """
        if len(self._motifs) == 0:
            raise ValueError("No motifs added. Call add_motif() first.")
        
        n_seqs, seq_length = sequences.shape
        result_seqs = sequences.copy()
        labels = np.zeros(n_seqs, dtype=np.int32)
        all_positions: List[List[MotifInstance]] = [[] for _ in range(n_seqs)]
        
        for i in range(n_seqs):
            # Determine number of instances
            if isinstance(n_instances, tuple):
                n_inst = self._rng.integers(n_instances[0], n_instances[1] + 1)
            else:
                n_inst = n_instances
            
            if n_inst == 0:
                continue
            
            used_positions = []
            
            for _ in range(n_inst):
                # Randomly select a motif
                motif, freq, allow_rc = self._motifs[
                    self._rng.integers(len(self._motifs))
                ]
                motif_len = motif.length
                
                # Find valid position
                max_attempts = 100
                for attempt in range(max_attempts):
                    pos = self._rng.integers(0, seq_length - motif_len + 1)
                    
                    # Check spacing
                    valid = True
                    for up in used_positions:
                        if abs(pos - up) < min_spacing:
                            valid = False
                            break
                    
                    if valid:
                        break
                else:
                    continue  # Couldn't find position
                
                # Insert
                if allow_rc and self._rng.random() < 0.5:
                    strand = "-"
                    instance = motif.reverse_complement().sample(1)[0]
                else:
                    strand = "+"
                    instance = motif.sample(1)[0]
                
                result_seqs[i, pos:pos + motif_len] = instance
                labels[i] = 1
                used_positions.append(pos)
                
                all_positions[i].append(MotifInstance(
                    motif_name=motif.name,
                    position=pos,
                    strand=strand,
                    sequence=instance,
                    score=motif.score(instance)
                ))
        
        return MotifInsertionResult(
            sequences=result_seqs,
            labels=labels,
            positions=all_positions
        )


# =============================================================================
# Common Biological Motifs
# =============================================================================

def tata_box(seed: Optional[int] = None) -> Motif:
    """Create TATA box motif (core promoter element)."""
    return Motif.from_consensus("TATAWAW", name="TATA_box", seed=seed)


def kozak_sequence(seed: Optional[int] = None) -> Motif:
    """Create Kozak consensus sequence (translation initiation)."""
    return Motif.from_consensus("GCCGCCATGG", name="Kozak", seed=seed)


def polya_signal(seed: Optional[int] = None) -> Motif:
    """Create poly(A) signal sequence."""
    return Motif.from_consensus("AATAAA", name="polyA_signal", seed=seed)


def sp1_site(seed: Optional[int] = None) -> Motif:
    """Create Sp1 transcription factor binding site."""
    # GC box
    return Motif.from_consensus("GGGCGG", name="Sp1", seed=seed)


def nfkb_site(seed: Optional[int] = None) -> Motif:
    """Create NF-κB binding site."""
    return Motif.from_consensus("GGGRNWYYCC", name="NFkB", seed=seed)


def creb_site(seed: Optional[int] = None) -> Motif:
    """Create CREB/ATF binding site (CRE element)."""
    return Motif.from_consensus("TGACGTCA", name="CREB", seed=seed)


def e_box(seed: Optional[int] = None) -> Motif:
    """Create E-box motif (bHLH TF binding)."""
    return Motif.from_consensus("CANNTG", name="E_box", seed=seed)


def cpg_island(length: int = 20, seed: Optional[int] = None) -> Motif:
    """
    Create CpG island motif (high CG content region).
    
    Parameters
    ----------
    length : int
        Length of the CpG island region.
    seed : int, optional
        Random seed.
    """
    # High probability of C and G
    pwm = np.array([
        [0.15, 0.35, 0.35, 0.15]  # ~70% GC
    ] * length)
    
    return Motif.from_pwm(pwm, name="CpG_island", seed=seed)

