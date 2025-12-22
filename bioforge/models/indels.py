"""
Insertion and deletion (indel) models for sequence evolution.

Provides realistic indel simulation with configurable length distributions
and position-specific rates.
"""

import numpy as np
from typing import Optional, Tuple, Literal, List
from dataclasses import dataclass


@dataclass
class IndelEvent:
    """Record of an indel event."""
    position: int
    length: int
    event_type: Literal["insertion", "deletion"]
    inserted_bases: Optional[np.ndarray] = None  # Only for insertions


class IndelModel:
    """
    Simulate insertions and deletions during sequence evolution.
    
    Supports multiple length distributions commonly observed in biological data:
    - Geometric: Most common, based on extension probability
    - Zipf (power-law): Heavy-tailed, better for structural variants
    - Negative binomial: Overdispersed counts
    - Fixed: All indels have same length
    
    Example
    -------
    >>> model = IndelModel(
    ...     insertion_rate=0.01,
    ...     deletion_rate=0.02,
    ...     length_distribution="geometric",
    ...     mean_length=3.0,
    ...     seed=42
    ... )
    >>> evolved, events = model.evolve(sequence, branch_length=0.1)
    """
    
    # Pre-computed for random base generation
    _BASES = np.array([0, 1, 2, 3], dtype=np.uint8)
    
    def __init__(
        self,
        insertion_rate: float = 0.01,
        deletion_rate: float = 0.01,
        length_distribution: Literal["geometric", "zipf", "negbin", "fixed"] = "geometric",
        mean_length: float = 2.0,
        max_length: int = 50,
        base_frequencies: Optional[np.ndarray] = None,
        seed: Optional[int] = None
    ):
        """
        Initialize the indel model.
        
        Parameters
        ----------
        insertion_rate : float
            Rate of insertions per site per unit time.
        deletion_rate : float
            Rate of deletions per site per unit time.
        length_distribution : str
            Distribution for indel lengths:
            - "geometric": P(L=k) ∝ (1-p)^(k-1) * p, mean = 1/p
            - "zipf": P(L=k) ∝ k^(-α), heavy-tailed
            - "negbin": Negative binomial, overdispersed
            - "fixed": All indels have exactly mean_length
        mean_length : float
            Mean indel length (used to parameterize distributions).
        max_length : int
            Maximum allowed indel length.
        base_frequencies : array-like, optional
            Nucleotide frequencies for inserted bases [A, C, G, T].
        seed : int, optional
            Random seed for reproducibility.
        """
        if insertion_rate < 0 or deletion_rate < 0:
            raise ValueError("Rates must be non-negative")
        if mean_length < 1:
            raise ValueError("mean_length must be >= 1")
            
        self.insertion_rate = insertion_rate
        self.deletion_rate = deletion_rate
        self.length_distribution = length_distribution
        self.mean_length = mean_length
        self.max_length = max_length
        
        # Base frequencies for insertions
        self._base_freq = np.array(base_frequencies) if base_frequencies is not None \
                          else np.array([0.25, 0.25, 0.25, 0.25])
        self._base_freq = self._base_freq / self._base_freq.sum()
        
        self._rng = np.random.default_rng(seed)
        
        # Pre-compute length distribution parameters
        self._setup_length_distribution()
    
    def _setup_length_distribution(self):
        """Pre-compute parameters for length sampling."""
        if self.length_distribution == "geometric":
            # Geometric: mean = 1/p, so p = 1/mean
            self._geom_p = 1.0 / self.mean_length
        elif self.length_distribution == "zipf":
            # Zipf: approximate α from mean (empirical fit)
            # For mean ≈ 2-3, α ≈ 2.0 works well
            self._zipf_alpha = max(1.1, 1.0 + 1.0 / (self.mean_length - 0.5))
        elif self.length_distribution == "negbin":
            # Negative binomial: parameterize by mean and dispersion
            self._nb_n = 2.0  # Dispersion parameter
            self._nb_p = self._nb_n / (self._nb_n + self.mean_length - 1)
    
    def _sample_length(self) -> int:
        """Sample an indel length from the configured distribution."""
        if self.length_distribution == "geometric":
            length = self._rng.geometric(self._geom_p)
        elif self.length_distribution == "zipf":
            # Use rejection sampling for bounded Zipf
            while True:
                length = self._rng.zipf(self._zipf_alpha)
                if length <= self.max_length:
                    break
        elif self.length_distribution == "negbin":
            length = 1 + self._rng.negative_binomial(self._nb_n, self._nb_p)
        elif self.length_distribution == "fixed":
            length = int(self.mean_length)
        else:
            raise ValueError(f"Unknown distribution: {self.length_distribution}")
        
        return min(length, self.max_length)
    
    def _generate_inserted_bases(self, length: int) -> np.ndarray:
        """Generate random bases for an insertion."""
        return self._rng.choice(
            self._BASES, 
            size=length, 
            p=self._base_freq
        ).astype(np.uint8)
    
    def apply_indels(
        self,
        sequence: np.ndarray,
        branch_length: float,
        return_events: bool = False
    ) -> Tuple[np.ndarray, Optional[List[IndelEvent]]]:
        """
        Apply insertions and deletions to a sequence.
        
        Parameters
        ----------
        sequence : np.ndarray
            Input sequence (index encoded, uint8).
        branch_length : float
            Evolutionary time (scales indel rates).
        return_events : bool
            If True, return list of IndelEvent objects.
            
        Returns
        -------
        evolved : np.ndarray
            Sequence after indels (length may differ).
        events : list of IndelEvent, optional
            Record of all indel events if return_events=True.
        """
        seq_list = list(sequence)  # Convert to list for efficient insert/delete
        events = [] if return_events else None
        
        # Calculate expected number of events
        seq_len = len(seq_list)
        expected_insertions = self.insertion_rate * seq_len * branch_length
        expected_deletions = self.deletion_rate * seq_len * branch_length
        
        # Sample actual number of events (Poisson)
        n_insertions = self._rng.poisson(expected_insertions)
        n_deletions = self._rng.poisson(expected_deletions)
        
        # Apply deletions first (from end to start to preserve positions)
        if n_deletions > 0 and len(seq_list) > 0:
            # Sample deletion positions
            del_positions = self._rng.choice(
                len(seq_list), 
                size=min(n_deletions, len(seq_list)),
                replace=False
            )
            del_positions = np.sort(del_positions)[::-1]  # Sort descending
            
            for pos in del_positions:
                if len(seq_list) == 0:
                    break
                del_length = min(self._sample_length(), len(seq_list) - pos)
                if del_length > 0:
                    del seq_list[pos:pos + del_length]
                    if events is not None:
                        events.append(IndelEvent(
                            position=pos,
                            length=del_length,
                            event_type="deletion"
                        ))
        
        # Apply insertions
        if n_insertions > 0 and len(seq_list) > 0:
            # Sample insertion positions (can be at any position including end)
            ins_positions = self._rng.integers(0, len(seq_list) + 1, size=n_insertions)
            ins_positions = np.sort(ins_positions)[::-1]  # Sort descending
            
            for pos in ins_positions:
                ins_length = self._sample_length()
                inserted = self._generate_inserted_bases(ins_length)
                
                # Insert bases
                for i, base in enumerate(inserted):
                    seq_list.insert(pos + i, base)
                
                if events is not None:
                    events.append(IndelEvent(
                        position=pos,
                        length=ins_length,
                        event_type="insertion",
                        inserted_bases=inserted
                    ))
        
        evolved = np.array(seq_list, dtype=np.uint8)
        
        if return_events:
            return evolved, events
        return evolved, None
    
    def get_gap_positions(
        self,
        original_length: int,
        evolved_length: int,
        events: List[IndelEvent]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute alignment gap positions from indel events.
        
        Useful for generating realistic alignment data with gaps.
        
        Returns
        -------
        original_gaps : np.ndarray
            Boolean mask of gap positions in original sequence alignment.
        evolved_gaps : np.ndarray  
            Boolean mask of gap positions in evolved sequence alignment.
        """
        # This would require tracking position mappings through indels
        # Simplified version: just mark where gaps would be needed
        max_len = max(original_length, evolved_length)
        original_gaps = np.zeros(max_len, dtype=bool)
        evolved_gaps = np.zeros(max_len, dtype=bool)
        
        if evolved_length < original_length:
            # Deletions: gaps in evolved sequence
            evolved_gaps[evolved_length:] = True
        elif evolved_length > original_length:
            # Insertions: gaps in original sequence
            original_gaps[original_length:] = True
            
        return original_gaps, evolved_gaps


class TKF91(IndelModel):
    """
    Thorne-Kishino-Felsenstein (1991) indel model.
    
    A principled probabilistic model where:
    - Each position has birth rate λ (insertion) and death rate μ (deletion)
    - Requires λ < μ for finite sequence lengths
    - Provides analytical alignment probabilities
    
    This is the gold standard for statistically rigorous indel simulation.
    
    Parameters
    ----------
    birth_rate : float
        Rate of insertions (λ). Must be < death_rate.
    death_rate : float
        Rate of deletions (μ).
    """
    
    def __init__(
        self,
        birth_rate: float = 0.01,
        death_rate: float = 0.02,
        base_frequencies: Optional[np.ndarray] = None,
        seed: Optional[int] = None
    ):
        if birth_rate >= death_rate:
            raise ValueError("TKF91 requires birth_rate < death_rate")
        
        self.birth_rate = birth_rate  # λ
        self.death_rate = death_rate  # μ
        
        # TKF91 has geometric length distribution by construction
        super().__init__(
            insertion_rate=birth_rate,
            deletion_rate=death_rate,
            length_distribution="geometric",
            mean_length=1.0,  # TKF91 uses single-base indels extended geometrically
            base_frequencies=base_frequencies,
            seed=seed
        )
    
    def equilibrium_length_distribution(self, mean_length: float = 100) -> np.ndarray:
        """
        Sample sequence length from TKF91 equilibrium distribution.
        
        At equilibrium, sequence length follows geometric distribution
        with parameter λ/μ.
        """
        p = 1 - self.birth_rate / self.death_rate
        length = self._rng.geometric(p) - 1 + int(mean_length * p)
        return max(1, length)


class TKF92(TKF91):
    """
    Thorne-Kishino-Felsenstein (1992) model with fragment insertions.
    
    Extension of TKF91 that allows multi-base insertions/deletions
    as coherent fragments, better modeling real biology.
    
    Parameters
    ----------
    birth_rate : float
        Rate of fragment insertions.
    death_rate : float
        Rate of deletions.
    fragment_extension : float
        Probability of extending a fragment by one more base (0 < r < 1).
        Higher values = longer average indels.
    """
    
    def __init__(
        self,
        birth_rate: float = 0.01,
        death_rate: float = 0.02,
        fragment_extension: float = 0.5,
        base_frequencies: Optional[np.ndarray] = None,
        seed: Optional[int] = None
    ):
        if not 0 < fragment_extension < 1:
            raise ValueError("fragment_extension must be between 0 and 1")
        
        self.fragment_extension = fragment_extension  # r parameter
        
        # Mean fragment length = 1/(1-r)
        mean_frag_length = 1.0 / (1.0 - fragment_extension)
        
        super(TKF91, self).__init__(
            insertion_rate=birth_rate,
            deletion_rate=death_rate,
            length_distribution="geometric",
            mean_length=mean_frag_length,
            base_frequencies=base_frequencies,
            seed=seed
        )
        
        self.birth_rate = birth_rate
        self.death_rate = death_rate

