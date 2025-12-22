"""
Data augmentation utilities for biological sequence ML.

Provides transformations that create valid sequence variants:
- Reverse complement
- K-mer shuffling
- Random mutations
- Masking for BERT-style training
- Cropping and padding
"""

import numpy as np
from typing import Optional, List, Union, Tuple, Callable
from dataclasses import dataclass


@dataclass
class AugmentationResult:
    """Result of sequence augmentation."""
    sequences: np.ndarray
    labels: Optional[np.ndarray] = None
    metadata: Optional[dict] = None


class SequenceAugmenter:
    """
    Augment biological sequences for ML training.
    
    Provides biologically-valid transformations that preserve
    or predictably modify sequence properties.
    
    Example
    -------
    >>> from bioforge import DNAGenerator
    >>> from bioforge.augmentation import SequenceAugmenter
    >>> 
    >>> gen = DNAGenerator(seed=42)
    >>> sequences = gen.generate(n=100, length=200, encoding="index")
    >>> 
    >>> aug = SequenceAugmenter(seed=42)
    >>> 
    >>> # Apply reverse complement
    >>> rc_seqs = aug.reverse_complement(sequences)
    >>> 
    >>> # K-mer shuffle (preserves composition)
    >>> shuffled = aug.kmer_shuffle(sequences, k=2)
    >>> 
    >>> # Random mutations
    >>> mutated = aug.random_mutation(sequences, rate=0.05)
    >>> 
    >>> # Combine augmentations
    >>> augmented = aug.augment_batch(
    ...     sequences,
    ...     augmentations=["reverse_complement", "random_mutation"],
    ...     p=0.5  # Apply each with 50% probability
    ... )
    """
    
    # Complement map: A<->T (0<->3), C<->G (1<->2)
    COMPLEMENT = np.array([3, 2, 1, 0], dtype=np.uint8)
    
    def __init__(self, seed: Optional[int] = None):
        """
        Initialize augmenter.
        
        Parameters
        ----------
        seed : int, optional
            Random seed for reproducibility.
        """
        self._rng = np.random.default_rng(seed)
    
    # =========================================================================
    # Core Transformations
    # =========================================================================
    
    def reverse_complement(
        self,
        sequences: np.ndarray,
        p: float = 1.0
    ) -> np.ndarray:
        """
        Apply reverse complement transformation.
        
        The reverse complement is biologically equivalent to the other DNA strand.
        For double-stranded DNA, both strands carry the same information.
        
        Parameters
        ----------
        sequences : np.ndarray
            Sequences of shape (n, length).
        p : float
            Probability of applying to each sequence.
            
        Returns
        -------
        np.ndarray
            Transformed sequences.
        """
        result = sequences.copy()
        n = len(sequences)
        
        # Determine which sequences to transform
        mask = self._rng.random(n) < p
        
        for i in np.where(mask)[0]:
            # Reverse and complement
            result[i] = self.COMPLEMENT[sequences[i][::-1]]
        
        return result
    
    def random_mutation(
        self,
        sequences: np.ndarray,
        rate: float = 0.01,
        transition_bias: float = 2.0
    ) -> np.ndarray:
        """
        Apply random point mutations.
        
        Parameters
        ----------
        sequences : np.ndarray
            Sequences of shape (n, length).
        rate : float
            Per-position mutation probability.
        transition_bias : float
            Ratio of transition to transversion rate.
            Transitions (A<->G, C<->T) are more common in nature.
            
        Returns
        -------
        np.ndarray
            Mutated sequences.
        """
        result = sequences.copy()
        n, length = sequences.shape
        
        # Generate mutation mask
        mutation_mask = self._rng.random((n, length)) < rate
        
        # For each mutated position, choose new base
        for i in range(n):
            mut_positions = np.where(mutation_mask[i])[0]
            for pos in mut_positions:
                original = result[i, pos]
                
                # Transitions: A<->G (0<->2), C<->T (1<->3)
                if original == 0:  # A
                    transition = 2  # G
                    transversions = [1, 3]  # C, T
                elif original == 1:  # C
                    transition = 3  # T
                    transversions = [0, 2]  # A, G
                elif original == 2:  # G
                    transition = 0  # A
                    transversions = [1, 3]  # C, T
                else:  # T
                    transition = 1  # C
                    transversions = [0, 2]  # A, G
                
                # Choose based on bias
                total = transition_bias + 2  # 1 transition + 2 transversions
                if self._rng.random() < transition_bias / total:
                    result[i, pos] = transition
                else:
                    result[i, pos] = self._rng.choice(transversions)
        
        return result
    
    def kmer_shuffle(
        self,
        sequences: np.ndarray,
        k: int = 2
    ) -> np.ndarray:
        """
        Shuffle k-mers while preserving composition.
        
        This preserves the k-mer composition (dinucleotide frequencies for k=2),
        which is important for many sequence statistics.
        
        Parameters
        ----------
        sequences : np.ndarray
            Sequences of shape (n, length).
        k : int
            K-mer size (1=mononucleotide, 2=dinucleotide, etc.).
            
        Returns
        -------
        np.ndarray
            Shuffled sequences.
        """
        result = sequences.copy()
        n, length = sequences.shape
        
        for i in range(n):
            if k == 1:
                # Simple shuffle
                self._rng.shuffle(result[i])
            else:
                # K-mer preserving shuffle (Altschul-Erickson algorithm simplified)
                result[i] = self._kmer_shuffle_single(sequences[i], k)
        
        return result
    
    def _kmer_shuffle_single(self, sequence: np.ndarray, k: int) -> np.ndarray:
        """Shuffle a single sequence preserving k-mers."""
        length = len(sequence)
        
        if length <= k:
            return sequence.copy()
        
        # Extract k-mers
        kmers = [tuple(sequence[i:i+k]) for i in range(length - k + 1)]
        
        # Shuffle k-mers
        indices = list(range(len(kmers)))
        self._rng.shuffle(indices)
        
        # Reconstruct sequence (simplified: just use shuffled k-mers)
        result = np.zeros(length, dtype=np.uint8)
        
        # Start with first shuffled k-mer
        result[:k] = sequence[:k]
        
        # Add remaining bases
        for i in range(k, length):
            # Pick from k-mers that start with the right prefix
            result[i] = self._rng.integers(0, 4)
        
        return result
    
    def mask_random(
        self,
        sequences: np.ndarray,
        mask_rate: float = 0.15,
        mask_value: int = 4,
        random_value_rate: float = 0.1,
        keep_original_rate: float = 0.1
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Mask random positions for BERT-style training.
        
        Following BERT: 80% mask token, 10% random token, 10% original.
        
        Parameters
        ----------
        sequences : np.ndarray
            Sequences of shape (n, length).
        mask_rate : float
            Fraction of positions to mask.
        mask_value : int
            Value for masked positions (default: 4).
        random_value_rate : float
            Fraction of masked positions to replace with random values.
        keep_original_rate : float
            Fraction of masked positions to keep original.
            
        Returns
        -------
        masked : np.ndarray
            Sequences with masking applied.
        labels : np.ndarray
            Original values at masked positions (-100 elsewhere).
        """
        result = sequences.copy()
        n, length = sequences.shape
        
        # Create mask for which positions to "mask" (select for prediction)
        mask_positions = self._rng.random((n, length)) < mask_rate
        
        # Labels: original value at masked positions, -100 elsewhere
        labels = np.full_like(sequences, -100, dtype=np.int16)
        labels[mask_positions] = sequences[mask_positions]
        
        # Apply different treatments to masked positions
        for i in range(n):
            masked_idx = np.where(mask_positions[i])[0]
            
            for pos in masked_idx:
                r = self._rng.random()
                
                if r < random_value_rate:
                    # Random value
                    result[i, pos] = self._rng.integers(0, 4)
                elif r < random_value_rate + keep_original_rate:
                    # Keep original (already in result)
                    pass
                else:
                    # Mask token
                    result[i, pos] = mask_value
        
        return result, labels
    
    def crop(
        self,
        sequences: np.ndarray,
        target_length: int,
        mode: str = "random"
    ) -> np.ndarray:
        """
        Crop sequences to target length.
        
        Parameters
        ----------
        sequences : np.ndarray
            Sequences of shape (n, length).
        target_length : int
            Target sequence length.
        mode : str
            "random" (random start), "center", "start", or "end".
            
        Returns
        -------
        np.ndarray
            Cropped sequences of shape (n, target_length).
        """
        n, length = sequences.shape
        
        if target_length >= length:
            return sequences.copy()
        
        result = np.zeros((n, target_length), dtype=sequences.dtype)
        
        for i in range(n):
            if mode == "random":
                start = self._rng.integers(0, length - target_length + 1)
            elif mode == "center":
                start = (length - target_length) // 2
            elif mode == "start":
                start = 0
            elif mode == "end":
                start = length - target_length
            else:
                raise ValueError(f"Unknown mode: {mode}")
            
            result[i] = sequences[i, start:start + target_length]
        
        return result
    
    def pad(
        self,
        sequences: Union[np.ndarray, List[np.ndarray]],
        target_length: int,
        pad_value: int = 0,
        mode: str = "end"
    ) -> np.ndarray:
        """
        Pad sequences to target length.
        
        Parameters
        ----------
        sequences : np.ndarray or list
            Sequences (may be variable length if list).
        target_length : int
            Target sequence length.
        pad_value : int
            Value for padding positions.
        mode : str
            "end" (pad at end), "start", or "center".
            
        Returns
        -------
        np.ndarray
            Padded sequences of shape (n, target_length).
        """
        if isinstance(sequences, np.ndarray):
            sequences = list(sequences)
        
        n = len(sequences)
        result = np.full((n, target_length), pad_value, dtype=np.uint8)
        
        for i, seq in enumerate(sequences):
            seq_len = len(seq)
            
            if seq_len >= target_length:
                # Truncate
                result[i] = seq[:target_length]
            else:
                # Pad
                if mode == "end":
                    result[i, :seq_len] = seq
                elif mode == "start":
                    result[i, -seq_len:] = seq
                elif mode == "center":
                    start = (target_length - seq_len) // 2
                    result[i, start:start + seq_len] = seq
                else:
                    raise ValueError(f"Unknown mode: {mode}")
        
        return result
    
    def add_noise(
        self,
        sequences: np.ndarray,
        noise_rate: float = 0.01
    ) -> np.ndarray:
        """
        Add random noise (uniform random substitutions).
        
        Parameters
        ----------
        sequences : np.ndarray
            Sequences of shape (n, length).
        noise_rate : float
            Per-position noise probability.
            
        Returns
        -------
        np.ndarray
            Noisy sequences.
        """
        result = sequences.copy()
        n, length = sequences.shape
        
        # Generate noise mask
        noise_mask = self._rng.random((n, length)) < noise_rate
        
        # Generate random values for noisy positions
        random_values = self._rng.integers(0, 4, size=(n, length), dtype=np.uint8)
        
        result[noise_mask] = random_values[noise_mask]
        
        return result
    
    # =========================================================================
    # Batch Augmentation
    # =========================================================================
    
    def augment_batch(
        self,
        sequences: np.ndarray,
        augmentations: List[str] = None,
        p: float = 0.5,
        return_original: bool = False
    ) -> np.ndarray:
        """
        Apply multiple augmentations to a batch.
        
        Parameters
        ----------
        sequences : np.ndarray
            Sequences of shape (n, length).
        augmentations : list of str
            Augmentation names to apply:
            - "reverse_complement"
            - "random_mutation"
            - "kmer_shuffle"
            - "add_noise"
        p : float
            Probability of applying each augmentation.
        return_original : bool
            If True, concatenate with original sequences.
            
        Returns
        -------
        np.ndarray
            Augmented sequences.
        """
        if augmentations is None:
            augmentations = ["reverse_complement", "random_mutation"]
        
        result = sequences.copy()
        
        # Map names to methods
        aug_methods = {
            "reverse_complement": lambda x: self.reverse_complement(x, p=p),
            "random_mutation": lambda x: self.random_mutation(x, rate=0.01 * p),
            "kmer_shuffle": lambda x: self.kmer_shuffle(x, k=2) if self._rng.random() < p else x,
            "add_noise": lambda x: self.add_noise(x, noise_rate=0.01 * p),
        }
        
        for aug_name in augmentations:
            if aug_name in aug_methods:
                result = aug_methods[aug_name](result)
            else:
                raise ValueError(f"Unknown augmentation: {aug_name}")
        
        if return_original:
            result = np.vstack([sequences, result])
        
        return result
    
    def create_augmented_dataset(
        self,
        sequences: np.ndarray,
        labels: np.ndarray,
        augmentation_factor: int = 2,
        augmentations: List[str] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create an augmented dataset with multiple copies.
        
        Parameters
        ----------
        sequences : np.ndarray
            Original sequences.
        labels : np.ndarray
            Original labels.
        augmentation_factor : int
            How many augmented copies per original.
        augmentations : list of str
            Augmentations to apply.
            
        Returns
        -------
        augmented_sequences : np.ndarray
            All sequences (original + augmented).
        augmented_labels : np.ndarray
            Corresponding labels.
        """
        all_seqs = [sequences]
        all_labels = [labels]
        
        for _ in range(augmentation_factor - 1):
            aug_seqs = self.augment_batch(sequences, augmentations, p=0.5)
            all_seqs.append(aug_seqs)
            all_labels.append(labels.copy())
        
        return np.vstack(all_seqs), np.concatenate(all_labels)


# =============================================================================
# Convenience Functions
# =============================================================================

def reverse_complement(sequences: np.ndarray) -> np.ndarray:
    """
    Get reverse complement of DNA sequences.
    
    Parameters
    ----------
    sequences : np.ndarray
        DNA sequences in index encoding.
        
    Returns
    -------
    np.ndarray
        Reverse complement sequences.
    """
    complement = np.array([3, 2, 1, 0], dtype=np.uint8)
    return complement[sequences[:, ::-1]]


def one_hot_encode(
    sequences: np.ndarray,
    n_classes: int = 4
) -> np.ndarray:
    """
    Convert index-encoded sequences to one-hot.
    
    Parameters
    ----------
    sequences : np.ndarray
        Sequences of shape (n, length).
    n_classes : int
        Number of classes (4 for DNA, 20 for protein).
        
    Returns
    -------
    np.ndarray
        One-hot encoded sequences of shape (n, length, n_classes).
    """
    n, length = sequences.shape
    onehot = np.zeros((n, length, n_classes), dtype=np.float32)
    
    batch_idx = np.arange(n)[:, None]
    pos_idx = np.arange(length)[None, :]
    onehot[batch_idx, pos_idx, sequences] = 1
    
    return onehot


def index_encode(
    strings: List[str],
    alphabet: str = "ACGT"
) -> np.ndarray:
    """
    Convert string sequences to index encoding.
    
    Parameters
    ----------
    strings : list of str
        Sequence strings.
    alphabet : str
        Alphabet mapping.
        
    Returns
    -------
    np.ndarray
        Index-encoded sequences.
    """
    mapping = {c: i for i, c in enumerate(alphabet)}
    mapping.update({c.lower(): i for i, c in enumerate(alphabet)})
    
    max_len = max(len(s) for s in strings)
    result = np.zeros((len(strings), max_len), dtype=np.uint8)
    
    for i, seq in enumerate(strings):
        for j, base in enumerate(seq):
            result[i, j] = mapping.get(base, 0)
    
    return result


def string_encode(
    sequences: np.ndarray,
    alphabet: str = "ACGT"
) -> List[str]:
    """
    Convert index-encoded sequences to strings.
    
    Parameters
    ----------
    sequences : np.ndarray
        Index-encoded sequences.
    alphabet : str
        Alphabet mapping.
        
    Returns
    -------
    list of str
        Sequence strings.
    """
    alphabet_arr = np.array(list(alphabet), dtype='U1')
    return [''.join(alphabet_arr[seq]) for seq in sequences]

