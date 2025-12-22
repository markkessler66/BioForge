"""
Sequencing noise and error models for realistic data simulation.

Adds the "reality layer" that distinguishes useful ML training data
from idealized simulations. Models include:

- Sequencing errors (platform-specific base-calling mistakes)
- Missing data patterns (random dropout, block missingness)
- Coverage bias (GC-dependent, low-complexity regions)
- Contamination (foreign sequence injection)
- Quality score simulation (Phred scores)
- Alignment artifacts (gap placement errors)
"""

import numpy as np
from typing import Optional, Tuple, List, Dict, Literal, Union
from dataclasses import dataclass, field
from enum import Enum


class Platform(Enum):
    """Sequencing platform with characteristic error profiles."""
    ILLUMINA = "illumina"       # Short-read, substitution-dominated
    PACBIO_HiFi = "pacbio_hifi" # Long-read, high accuracy
    PACBIO_CLR = "pacbio_clr"   # Long-read, indel-heavy
    NANOPORE = "nanopore"       # Long-read, systematic errors
    SANGER = "sanger"           # Gold standard, very low error


@dataclass
class ErrorProfile:
    """Error characteristics for a sequencing platform."""
    substitution_rate: float    # Per-base substitution probability
    insertion_rate: float       # Per-base insertion probability
    deletion_rate: float        # Per-base deletion probability
    
    # Substitution bias matrix [from][to] - rows should sum to 1
    # Order: A, C, G, T
    substitution_matrix: Optional[np.ndarray] = None
    
    # Quality score distribution parameters
    mean_quality: float = 30.0  # Mean Phred score
    quality_std: float = 5.0    # Std dev of quality scores
    
    # Position-dependent error increase (3' end degradation)
    position_decay: float = 0.0  # Error rate multiplier per 100bp


# Pre-defined platform profiles based on empirical data
PLATFORM_PROFILES = {
    Platform.ILLUMINA: ErrorProfile(
        substitution_rate=0.001,   # ~0.1% per base (Q30)
        insertion_rate=0.0001,
        deletion_rate=0.0001,
        mean_quality=35.0,
        quality_std=5.0,
        position_decay=0.1,  # Quality drops toward 3' end
        substitution_matrix=np.array([
            # A -> [A, C, G, T]  (transitions more common than transversions)
            [0.0, 0.1, 0.8, 0.1],  # A: mostly A->G transition
            [0.1, 0.0, 0.1, 0.8],  # C: mostly C->T transition
            [0.8, 0.1, 0.0, 0.1],  # G: mostly G->A transition
            [0.1, 0.8, 0.1, 0.0],  # T: mostly T->C transition
        ])
    ),
    Platform.PACBIO_HiFi: ErrorProfile(
        substitution_rate=0.001,
        insertion_rate=0.001,
        deletion_rate=0.001,
        mean_quality=30.0,
        quality_std=3.0,
        position_decay=0.0,
    ),
    Platform.PACBIO_CLR: ErrorProfile(
        substitution_rate=0.01,
        insertion_rate=0.05,   # Indel-heavy
        deletion_rate=0.05,
        mean_quality=15.0,
        quality_std=5.0,
        position_decay=0.0,
    ),
    Platform.NANOPORE: ErrorProfile(
        substitution_rate=0.02,
        insertion_rate=0.03,
        deletion_rate=0.03,
        mean_quality=12.0,
        quality_std=4.0,
        position_decay=0.0,
        # Nanopore has homopolymer issues - modeled in apply method
    ),
    Platform.SANGER: ErrorProfile(
        substitution_rate=0.0001,
        insertion_rate=0.00001,
        deletion_rate=0.00001,
        mean_quality=40.0,
        quality_std=5.0,
        position_decay=0.2,  # Quality drops at ends
    ),
}


class SequencingErrorModel:
    """
    Simulate sequencing errors based on platform characteristics.
    
    Models base-calling errors including substitutions, insertions,
    and deletions with platform-specific rates and biases.
    
    Example
    -------
    >>> model = SequencingErrorModel(platform="illumina", seed=42)
    >>> noisy_seq = model.apply(clean_sequence)
    >>> 
    >>> # With quality scores
    >>> noisy_seq, qualities = model.apply(clean_sequence, return_quality=True)
    """
    
    # Pre-computed for random base generation
    _BASES = np.array([0, 1, 2, 3], dtype=np.uint8)
    
    def __init__(
        self,
        platform: Union[Platform, str] = Platform.ILLUMINA,
        error_rate_multiplier: float = 1.0,
        custom_profile: Optional[ErrorProfile] = None,
        seed: Optional[int] = None
    ):
        """
        Initialize error model.
        
        Parameters
        ----------
        platform : Platform or str
            Sequencing platform to emulate.
        error_rate_multiplier : float
            Scale all error rates by this factor.
        custom_profile : ErrorProfile, optional
            Override platform defaults with custom error profile.
        seed : int, optional
            Random seed.
        """
        if isinstance(platform, str):
            platform = Platform(platform.lower())
        
        self.platform = platform
        self.error_rate_multiplier = error_rate_multiplier
        
        if custom_profile is not None:
            self.profile = custom_profile
        else:
            self.profile = PLATFORM_PROFILES[platform]
        
        self._rng = np.random.default_rng(seed)
        
        # Ensure substitution matrix exists
        if self.profile.substitution_matrix is None:
            # Default: uniform substitution to other bases
            self.profile.substitution_matrix = np.array([
                [0.0, 1/3, 1/3, 1/3],
                [1/3, 0.0, 1/3, 1/3],
                [1/3, 1/3, 0.0, 1/3],
                [1/3, 1/3, 1/3, 0.0],
            ])
    
    def _position_error_rate(self, position: int, length: int) -> float:
        """Calculate position-dependent error rate multiplier."""
        if self.profile.position_decay == 0:
            return 1.0
        
        # Error increases toward 3' end
        relative_pos = position / length
        return 1.0 + self.profile.position_decay * relative_pos
    
    def apply(
        self,
        sequence: np.ndarray,
        return_quality: bool = False,
        return_mask: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, ...]]:
        """
        Apply sequencing errors to a sequence.
        
        Parameters
        ----------
        sequence : np.ndarray
            Clean sequence (index encoded, uint8).
        return_quality : bool
            Also return Phred quality scores.
        return_mask : bool
            Also return boolean mask of error positions.
            
        Returns
        -------
        noisy : np.ndarray
            Sequence with errors applied.
        quality : np.ndarray, optional
            Phred quality scores (0-42 range).
        error_mask : np.ndarray, optional
            Boolean mask where True indicates an error.
        """
        length = len(sequence)
        mult = self.error_rate_multiplier
        
        # Work with list for potential length changes from indels
        result = list(sequence)
        error_positions = []
        
        # Calculate per-position error probabilities
        sub_rate = self.profile.substitution_rate * mult
        ins_rate = self.profile.insertion_rate * mult
        del_rate = self.profile.deletion_rate * mult
        
        # Process from end to preserve indices during deletions
        positions = list(range(length))
        self._rng.shuffle(positions)  # Randomize order
        
        for pos in sorted(positions, reverse=True):
            pos_mult = self._position_error_rate(pos, length)
            
            # Deletion
            if self._rng.random() < del_rate * pos_mult:
                if len(result) > 1:  # Keep at least 1 base
                    del result[pos]
                    error_positions.append(pos)
                continue
            
            # Insertion
            if self._rng.random() < ins_rate * pos_mult:
                new_base = self._rng.integers(0, 4)
                result.insert(pos, new_base)
                error_positions.append(pos)
            
            # Substitution
            if pos < len(result) and self._rng.random() < sub_rate * pos_mult:
                original = result[pos]
                # Sample new base from substitution matrix
                probs = self.profile.substitution_matrix[original]
                new_base = self._rng.choice(4, p=probs)
                result[pos] = new_base
                error_positions.append(pos)
        
        noisy = np.array(result, dtype=np.uint8)
        
        outputs = [noisy]
        
        if return_quality:
            quality = self._generate_quality_scores(len(noisy), error_positions)
            outputs.append(quality)
        
        if return_mask:
            mask = np.zeros(len(noisy), dtype=bool)
            for pos in error_positions:
                if pos < len(mask):
                    mask[pos] = True
            outputs.append(mask)
        
        if len(outputs) == 1:
            return outputs[0]
        return tuple(outputs)
    
    def _generate_quality_scores(
        self,
        length: int,
        error_positions: List[int]
    ) -> np.ndarray:
        """Generate Phred quality scores."""
        # Base quality from normal distribution
        quality = self._rng.normal(
            self.profile.mean_quality,
            self.profile.quality_std,
            size=length
        )
        
        # Position-dependent degradation
        if self.profile.position_decay > 0:
            positions = np.arange(length) / length
            quality -= positions * self.profile.position_decay * 10
        
        # Lower quality at error positions
        for pos in error_positions:
            if pos < length:
                quality[pos] = self._rng.uniform(2, 15)
        
        # Clamp to valid range
        quality = np.clip(quality, 0, 42).astype(np.uint8)
        
        return quality
    
    def apply_batch(
        self,
        sequences: np.ndarray,
        return_quality: bool = False
    ) -> Union[List[np.ndarray], Tuple[List[np.ndarray], List[np.ndarray]]]:
        """
        Apply errors to multiple sequences.
        
        Returns lists since sequences may have different lengths after indels.
        """
        results = []
        qualities = [] if return_quality else None
        
        for seq in sequences:
            if return_quality:
                noisy, qual = self.apply(seq, return_quality=True)
                results.append(noisy)
                qualities.append(qual)
            else:
                results.append(self.apply(seq))
        
        if return_quality:
            return results, qualities
        return results


class MissingDataModel:
    """
    Simulate missing data patterns in sequences.
    
    Models various causes of missing data:
    - Random per-site dropout (sequencing failure, filtering)
    - Block missingness (failed runs, low-coverage regions)
    - Taxon-specific dropout (uneven sampling)
    - Low-complexity masking
    
    Example
    -------
    >>> model = MissingDataModel(
    ...     random_rate=0.05,
    ...     block_rate=0.1,
    ...     block_size_mean=20,
    ...     seed=42
    ... )
    >>> masked_seq, mask = model.apply(sequence, return_mask=True)
    """
    
    # Special value for missing data (commonly used: 255, 4, or -1)
    MISSING_VALUE = 255
    
    def __init__(
        self,
        random_rate: float = 0.01,
        block_rate: float = 0.05,
        block_size_mean: int = 20,
        block_size_std: float = 10.0,
        low_complexity_mask: bool = False,
        taxon_dropout_rate: float = 0.0,
        missing_value: int = 255,
        seed: Optional[int] = None
    ):
        """
        Initialize missing data model.
        
        Parameters
        ----------
        random_rate : float
            Per-site probability of random missingness.
        block_rate : float
            Probability of a block of missing data starting.
        block_size_mean : int
            Mean size of missing blocks.
        block_size_std : float
            Std dev of block sizes.
        low_complexity_mask : bool
            Mask low-complexity regions (homopolymers, repeats).
        taxon_dropout_rate : float
            Probability of entire sequence being dropped.
        missing_value : int
            Value to use for missing positions (default 255).
        seed : int, optional
            Random seed.
        """
        self.random_rate = random_rate
        self.block_rate = block_rate
        self.block_size_mean = block_size_mean
        self.block_size_std = block_size_std
        self.low_complexity_mask = low_complexity_mask
        self.taxon_dropout_rate = taxon_dropout_rate
        self.missing_value = missing_value
        self._rng = np.random.default_rng(seed)
    
    def apply(
        self,
        sequence: np.ndarray,
        return_mask: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        Apply missing data to a sequence.
        
        Parameters
        ----------
        sequence : np.ndarray
            Input sequence (index encoded).
        return_mask : bool
            Also return boolean mask of missing positions.
            
        Returns
        -------
        masked : np.ndarray
            Sequence with missing positions set to missing_value.
        mask : np.ndarray, optional
            Boolean mask where True indicates missing.
        """
        length = len(sequence)
        mask = np.zeros(length, dtype=bool)
        
        # Random per-site missingness
        if self.random_rate > 0:
            random_mask = self._rng.random(length) < self.random_rate
            mask |= random_mask
        
        # Block missingness
        if self.block_rate > 0:
            pos = 0
            while pos < length:
                if self._rng.random() < self.block_rate:
                    # Start a block
                    block_size = max(1, int(self._rng.normal(
                        self.block_size_mean, self.block_size_std
                    )))
                    end = min(pos + block_size, length)
                    mask[pos:end] = True
                    pos = end
                else:
                    pos += 1
        
        # Low-complexity masking
        if self.low_complexity_mask:
            lc_mask = self._detect_low_complexity(sequence)
            mask |= lc_mask
        
        # Apply mask
        masked = sequence.copy()
        masked[mask] = self.missing_value
        
        if return_mask:
            return masked, mask
        return masked
    
    def _detect_low_complexity(
        self,
        sequence: np.ndarray,
        homopolymer_threshold: int = 5,
        dinuc_repeat_threshold: int = 4
    ) -> np.ndarray:
        """Detect low-complexity regions (homopolymers, repeats)."""
        length = len(sequence)
        mask = np.zeros(length, dtype=bool)
        
        # Detect homopolymers
        run_length = 1
        for i in range(1, length):
            if sequence[i] == sequence[i-1]:
                run_length += 1
            else:
                if run_length >= homopolymer_threshold:
                    mask[i-run_length:i] = True
                run_length = 1
        
        # Check last run
        if run_length >= homopolymer_threshold:
            mask[length-run_length:] = True
        
        return mask
    
    def apply_batch(
        self,
        sequences: np.ndarray,
        return_masks: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Apply missing data to a batch of sequences."""
        n, length = sequences.shape
        
        # Taxon-level dropout
        taxon_mask = self._rng.random(n) < self.taxon_dropout_rate
        
        masked = sequences.copy()
        all_masks = np.zeros_like(sequences, dtype=bool)
        
        for i in range(n):
            if taxon_mask[i]:
                # Entire sequence missing
                masked[i, :] = self.missing_value
                all_masks[i, :] = True
            else:
                masked[i], all_masks[i] = self.apply(
                    sequences[i], return_mask=True
                )
        
        if return_masks:
            return masked, all_masks
        return masked


class CoverageBiasModel:
    """
    Simulate coverage-dependent noise and bias.
    
    Models:
    - GC bias (coverage varies with GC content)
    - Low-coverage noise (higher error in low-depth regions)
    - Random coverage variation
    
    Example
    -------
    >>> model = CoverageBiasModel(
    ...     gc_bias_strength=0.5,
    ...     mean_coverage=30,
    ...     seed=42
    ... )
    >>> coverage = model.get_coverage(sequence)
    >>> noisy_seq = model.apply_coverage_noise(sequence, coverage)
    """
    
    def __init__(
        self,
        gc_bias_strength: float = 0.3,
        gc_optimal: float = 0.5,
        mean_coverage: float = 30.0,
        coverage_variance: float = 10.0,
        low_coverage_threshold: float = 5.0,
        low_coverage_error_boost: float = 3.0,
        seed: Optional[int] = None
    ):
        """
        Initialize coverage bias model.
        
        Parameters
        ----------
        gc_bias_strength : float
            Strength of GC bias (0 = none, 1 = strong).
        gc_optimal : float
            Optimal GC content (typically 0.4-0.5).
        mean_coverage : float
            Mean sequencing depth.
        coverage_variance : float
            Variance in coverage.
        low_coverage_threshold : float
            Coverage below this is considered "low".
        low_coverage_error_boost : float
            Error rate multiplier for low-coverage regions.
        seed : int, optional
            Random seed.
        """
        self.gc_bias_strength = gc_bias_strength
        self.gc_optimal = gc_optimal
        self.mean_coverage = mean_coverage
        self.coverage_variance = coverage_variance
        self.low_coverage_threshold = low_coverage_threshold
        self.low_coverage_error_boost = low_coverage_error_boost
        self._rng = np.random.default_rng(seed)
    
    def _calculate_gc_content(
        self,
        sequence: np.ndarray,
        window_size: int = 100
    ) -> np.ndarray:
        """Calculate local GC content in sliding windows."""
        length = len(sequence)
        gc_content = np.zeros(length, dtype=np.float32)
        
        # GC bases are indices 1 (C) and 2 (G)
        is_gc = (sequence == 1) | (sequence == 2)
        
        # Sliding window GC calculation
        half_window = window_size // 2
        for i in range(length):
            start = max(0, i - half_window)
            end = min(length, i + half_window)
            gc_content[i] = is_gc[start:end].mean()
        
        return gc_content
    
    def get_coverage(
        self,
        sequence: np.ndarray,
        window_size: int = 100
    ) -> np.ndarray:
        """
        Calculate position-specific coverage based on GC content.
        
        Returns
        -------
        coverage : np.ndarray
            Estimated coverage depth at each position.
        """
        gc_content = self._calculate_gc_content(sequence, window_size)
        
        # GC bias: coverage drops away from optimal GC
        gc_deviation = np.abs(gc_content - self.gc_optimal)
        gc_penalty = 1.0 - self.gc_bias_strength * gc_deviation * 2
        gc_penalty = np.clip(gc_penalty, 0.1, 1.0)
        
        # Base coverage with random variation
        base_coverage = self._rng.normal(
            self.mean_coverage,
            np.sqrt(self.coverage_variance),
            size=len(sequence)
        )
        base_coverage = np.clip(base_coverage, 0, None)
        
        # Apply GC bias
        coverage = base_coverage * gc_penalty
        
        return coverage.astype(np.float32)
    
    def apply_coverage_noise(
        self,
        sequence: np.ndarray,
        coverage: np.ndarray,
        error_model: Optional[SequencingErrorModel] = None
    ) -> np.ndarray:
        """
        Apply coverage-dependent noise to a sequence.
        
        Low-coverage regions get higher error rates.
        
        Parameters
        ----------
        sequence : np.ndarray
            Input sequence.
        coverage : np.ndarray
            Coverage at each position.
        error_model : SequencingErrorModel, optional
            Error model to use. Creates default Illumina if not provided.
        """
        if error_model is None:
            error_model = SequencingErrorModel(Platform.ILLUMINA, seed=self._rng.integers(2**32))
        
        result = sequence.copy()
        
        # Identify low-coverage positions
        low_cov_mask = coverage < self.low_coverage_threshold
        
        # Apply boosted errors to low-coverage positions
        for i in np.where(low_cov_mask)[0]:
            if self._rng.random() < error_model.profile.substitution_rate * self.low_coverage_error_boost:
                # Random substitution
                original = result[i]
                probs = error_model.profile.substitution_matrix[original]
                result[i] = self._rng.choice(4, p=probs)
        
        return result


class ContaminationModel:
    """
    Simulate sequence contamination from foreign sources.
    
    Models:
    - Random foreign sequence insertion
    - Chimeric sequences (fusion of two sources)
    - Index hopping (sample cross-contamination)
    
    Example
    -------
    >>> model = ContaminationModel(
    ...     contamination_rate=0.01,
    ...     contaminant_pool=foreign_sequences,
    ...     seed=42
    ... )
    >>> contaminated = model.apply(sequence)
    """
    
    def __init__(
        self,
        contamination_rate: float = 0.01,
        contaminant_pool: Optional[List[np.ndarray]] = None,
        chimera_rate: float = 0.001,
        index_hop_rate: float = 0.0,
        seed: Optional[int] = None
    ):
        """
        Initialize contamination model.
        
        Parameters
        ----------
        contamination_rate : float
            Probability of contamination per sequence.
        contaminant_pool : list of np.ndarray, optional
            Pool of contaminant sequences. Random sequences used if not provided.
        chimera_rate : float
            Probability of chimera formation.
        index_hop_rate : float
            Probability of index hopping (batch context needed).
        seed : int, optional
            Random seed.
        """
        self.contamination_rate = contamination_rate
        self.contaminant_pool = contaminant_pool
        self.chimera_rate = chimera_rate
        self.index_hop_rate = index_hop_rate
        self._rng = np.random.default_rng(seed)
    
    def _generate_random_contaminant(self, length: int) -> np.ndarray:
        """Generate a random contaminant sequence."""
        return self._rng.integers(0, 4, size=length, dtype=np.uint8)
    
    def apply(
        self,
        sequence: np.ndarray,
        return_info: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, Dict]]:
        """
        Apply contamination to a sequence.
        
        Parameters
        ----------
        sequence : np.ndarray
            Input sequence.
        return_info : bool
            Also return info about contamination applied.
            
        Returns
        -------
        result : np.ndarray
            Possibly contaminated sequence.
        info : dict, optional
            Info about contamination (type, positions, etc.).
        """
        info = {"contaminated": False, "type": None}
        result = sequence.copy()
        
        # Check for chimera formation
        if self._rng.random() < self.chimera_rate:
            info["contaminated"] = True
            info["type"] = "chimera"
            
            # Pick a breakpoint
            breakpoint = self._rng.integers(len(sequence) // 4, 3 * len(sequence) // 4)
            
            # Get contaminant
            if self.contaminant_pool:
                contam = self._rng.choice(self.contaminant_pool)
                if len(contam) > len(sequence) - breakpoint:
                    contam = contam[:len(sequence) - breakpoint]
            else:
                contam = self._generate_random_contaminant(len(sequence) - breakpoint)
            
            # Create chimera
            result[breakpoint:breakpoint + len(contam)] = contam[:len(result) - breakpoint]
            info["breakpoint"] = breakpoint
        
        # Check for general contamination
        elif self._rng.random() < self.contamination_rate:
            info["contaminated"] = True
            info["type"] = "insertion"
            
            # Insert contaminating fragment
            insert_pos = self._rng.integers(0, len(sequence))
            insert_len = self._rng.integers(10, min(50, len(sequence) // 4))
            
            if self.contaminant_pool:
                contam = self._rng.choice(self.contaminant_pool)
                fragment = contam[:insert_len] if len(contam) >= insert_len else contam
            else:
                fragment = self._generate_random_contaminant(insert_len)
            
            end_pos = min(insert_pos + len(fragment), len(result))
            result[insert_pos:end_pos] = fragment[:end_pos - insert_pos]
            info["position"] = insert_pos
            info["length"] = end_pos - insert_pos
        
        if return_info:
            return result, info
        return result
    
    def apply_batch(
        self,
        sequences: np.ndarray,
        return_info: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, List[Dict]]]:
        """Apply contamination to a batch, including index hopping."""
        n = len(sequences)
        results = sequences.copy()
        infos = []
        
        for i in range(n):
            # Check for index hopping (swap with another sample)
            if self.index_hop_rate > 0 and self._rng.random() < self.index_hop_rate:
                other_idx = self._rng.integers(0, n)
                if other_idx != i:
                    results[i] = sequences[other_idx].copy()
                    infos.append({"contaminated": True, "type": "index_hop", "source": other_idx})
                    continue
            
            result, info = self.apply(sequences[i], return_info=True)
            results[i] = result
            infos.append(info)
        
        if return_info:
            return results, infos
        return results


class AlignmentArtifactModel:
    """
    Simulate alignment artifacts and errors.
    
    Models errors introduced during sequence alignment:
    - Gap placement ambiguity
    - Misalignment near indels
    - Edge effects
    
    Example
    -------
    >>> model = AlignmentArtifactModel(
    ...     gap_shift_rate=0.1,
    ...     edge_error_rate=0.05,
    ...     seed=42
    ... )
    >>> aligned_with_errors = model.apply(aligned_sequence)
    """
    
    def __init__(
        self,
        gap_shift_rate: float = 0.1,
        gap_shift_distance: int = 3,
        edge_error_rate: float = 0.05,
        edge_size: int = 10,
        seed: Optional[int] = None
    ):
        """
        Initialize alignment artifact model.
        
        Parameters
        ----------
        gap_shift_rate : float
            Probability of shifting gap positions.
        gap_shift_distance : int
            Maximum distance to shift gaps.
        edge_error_rate : float
            Error rate at sequence edges.
        edge_size : int
            Size of edge region with elevated errors.
        seed : int, optional
            Random seed.
        """
        self.gap_shift_rate = gap_shift_rate
        self.gap_shift_distance = gap_shift_distance
        self.edge_error_rate = edge_error_rate
        self.edge_size = edge_size
        self._rng = np.random.default_rng(seed)
    
    def apply(
        self,
        sequence: np.ndarray,
        gap_value: int = 255
    ) -> np.ndarray:
        """
        Apply alignment artifacts to a sequence.
        
        Parameters
        ----------
        sequence : np.ndarray
            Aligned sequence (may contain gaps).
        gap_value : int
            Value representing gaps.
        """
        result = sequence.copy()
        length = len(result)
        
        # Shift gaps
        gap_positions = np.where(result == gap_value)[0]
        for pos in gap_positions:
            if self._rng.random() < self.gap_shift_rate:
                shift = self._rng.integers(-self.gap_shift_distance, self.gap_shift_distance + 1)
                new_pos = pos + shift
                if 0 <= new_pos < length and result[new_pos] != gap_value:
                    # Swap gap with the position it shifts to
                    result[pos], result[new_pos] = result[new_pos], result[pos]
        
        # Edge errors
        edge_positions = list(range(min(self.edge_size, length))) + \
                        list(range(max(0, length - self.edge_size), length))
        
        for pos in edge_positions:
            if result[pos] != gap_value and self._rng.random() < self.edge_error_rate:
                # Random substitution at edge
                result[pos] = self._rng.integers(0, 4)
        
        return result


class NoiseLayer:
    """
    Composite noise layer combining multiple error sources.
    
    Convenient wrapper that applies multiple noise models in sequence,
    representing a realistic data generation pipeline.
    
    Example
    -------
    >>> layer = NoiseLayer(
    ...     sequencing_errors=True,
    ...     missing_data=True,
    ...     gc_bias=True,
    ...     platform="illumina",
    ...     seed=42
    ... )
    >>> noisy_data = layer.apply(clean_data)
    """
    
    def __init__(
        self,
        sequencing_errors: bool = True,
        missing_data: bool = True,
        gc_bias: bool = False,
        contamination: bool = False,
        alignment_artifacts: bool = False,
        platform: Union[Platform, str] = Platform.ILLUMINA,
        error_rate_multiplier: float = 1.0,
        missing_rate: float = 0.02,
        contamination_rate: float = 0.01,
        seed: Optional[int] = None
    ):
        """
        Initialize composite noise layer.
        
        Parameters
        ----------
        sequencing_errors : bool
            Apply platform-specific sequencing errors.
        missing_data : bool
            Apply missing data patterns.
        gc_bias : bool
            Apply GC-dependent coverage bias.
        contamination : bool
            Apply contamination.
        alignment_artifacts : bool
            Apply alignment artifacts.
        platform : Platform or str
            Sequencing platform for error profile.
        error_rate_multiplier : float
            Scale error rates.
        missing_rate : float
            Overall missing data rate.
        contamination_rate : float
            Contamination rate.
        seed : int, optional
            Random seed.
        """
        self._rng = np.random.default_rng(seed)
        
        self.models = []
        
        if sequencing_errors:
            self.models.append(("sequencing", SequencingErrorModel(
                platform=platform,
                error_rate_multiplier=error_rate_multiplier,
                seed=self._rng.integers(2**31)
            )))
        
        if missing_data:
            self.models.append(("missing", MissingDataModel(
                random_rate=missing_rate / 2,
                block_rate=missing_rate / 2,
                seed=self._rng.integers(2**31)
            )))
        
        if gc_bias:
            self.models.append(("coverage", CoverageBiasModel(
                seed=self._rng.integers(2**31)
            )))
        
        if contamination:
            self.models.append(("contamination", ContaminationModel(
                contamination_rate=contamination_rate,
                seed=self._rng.integers(2**31)
            )))
        
        if alignment_artifacts:
            self.models.append(("alignment", AlignmentArtifactModel(
                seed=self._rng.integers(2**31)
            )))
    
    def apply(
        self,
        sequence: np.ndarray,
        return_info: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, Dict]]:
        """
        Apply all noise models to a sequence.
        
        Parameters
        ----------
        sequence : np.ndarray
            Clean input sequence.
        return_info : bool
            Return info about applied noise.
        """
        result = sequence.copy()
        info = {}
        
        for name, model in self.models:
            if name == "sequencing":
                result = model.apply(result)
            elif name == "missing":
                result, mask = model.apply(result, return_mask=True)
                info["missing_fraction"] = mask.mean()
            elif name == "coverage":
                coverage = model.get_coverage(result)
                result = model.apply_coverage_noise(result, coverage)
                info["mean_coverage"] = coverage.mean()
            elif name == "contamination":
                result, contam_info = model.apply(result, return_info=True)
                info["contaminated"] = contam_info["contaminated"]
            elif name == "alignment":
                result = model.apply(result)
        
        if return_info:
            return result, info
        return result
    
    def apply_batch(self, sequences: np.ndarray) -> np.ndarray:
        """Apply noise to a batch of sequences."""
        # Handle potential length changes from indels
        results = []
        for seq in sequences:
            results.append(self.apply(seq))
        
        # If all same length, return array; otherwise return list
        lengths = [len(r) for r in results]
        if len(set(lengths)) == 1:
            return np.stack(results)
        return results



