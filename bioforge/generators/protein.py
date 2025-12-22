"""
Protein sequence generation with configurable parameters.
"""

import numpy as np
from typing import Optional, Union, Literal
from dataclasses import dataclass

try:
    import cupy as cp
    HAS_CUDA = True
except ImportError:
    HAS_CUDA = False


# Standard amino acid frequencies from UniProt (approximate)
DEFAULT_AA_FREQUENCIES = {
    'A': 0.0825, 'R': 0.0553, 'N': 0.0406, 'D': 0.0545, 'C': 0.0137,
    'Q': 0.0393, 'E': 0.0675, 'G': 0.0707, 'H': 0.0227, 'I': 0.0596,
    'L': 0.0966, 'K': 0.0584, 'M': 0.0242, 'F': 0.0386, 'P': 0.0470,
    'S': 0.0656, 'T': 0.0534, 'W': 0.0108, 'Y': 0.0292, 'V': 0.0687
}

# Use tuple for immutable static data (marginally faster lookups, signals immutability)
AMINO_ACIDS = tuple(DEFAULT_AA_FREQUENCIES.keys())


@dataclass 
class ProteinMetadata:
    """Metadata for generated protein sequences."""
    length: int
    seed: Optional[int]
    hydrophobicity_mean: Optional[float] = None


class ProteinGenerator:
    """
    Generate synthetic protein sequences with configurable amino acid distributions.
    
    Example
    -------
    >>> gen = ProteinGenerator(seed=42)
    >>> sequences = gen.generate(n=100, length=200)
    >>> sequences.shape
    (100, 200)
    
    >>> # One-hot encoded for ML (20 amino acids)
    >>> onehot = gen.generate(n=100, length=200, encoding="onehot")
    >>> onehot.shape
    (100, 200, 20)
    """
    
    AA_TO_IDX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}
    IDX_TO_AA = {i: aa for i, aa in enumerate(AMINO_ACIDS)}
    
    # Kyte-Doolittle hydrophobicity scale
    HYDROPHOBICITY = {
        'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5,
        'Q': -3.5, 'E': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5,
        'L': 3.8, 'K': -3.9, 'M': 1.9, 'F': 2.8, 'P': -1.6,
        'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2
    }
    
    def __init__(
        self,
        aa_frequencies: Optional[dict] = None,
        seed: Optional[int] = None,
        use_gpu: bool = False
    ):
        """
        Initialize the protein generator.
        
        Parameters
        ----------
        aa_frequencies : dict, optional
            Custom amino acid frequencies. Uses UniProt averages if not provided.
        seed : int, optional
            Random seed for reproducibility.
        use_gpu : bool
            Use GPU acceleration if available.
        """
        self.aa_frequencies = aa_frequencies or DEFAULT_AA_FREQUENCIES
        self.seed = seed
        self.use_gpu = use_gpu and HAS_CUDA
        
        # Convert to probability array
        self._probs = np.array([self.aa_frequencies[aa] for aa in AMINO_ACIDS])
        self._probs /= self._probs.sum()  # Normalize
        
        if self.use_gpu:
            self._rng = cp.random.default_rng(seed)
            self._xp = cp
        else:
            self._rng = np.random.default_rng(seed)
            self._xp = np
    
    def generate(
        self,
        n: int,
        length: int,
        encoding: Literal["index", "onehot", "string"] = "index",
        return_metadata: bool = False
    ) -> Union[np.ndarray, tuple]:
        """
        Generate synthetic protein sequences.
        
        Parameters
        ----------
        n : int
            Number of sequences to generate.
        length : int
            Length of each sequence.
        encoding : str
            Output encoding:
            - "index": Integer indices 0-19
            - "onehot": One-hot encoded (n, length, 20)
            - "string": List of string sequences
        return_metadata : bool
            If True, return (sequences, metadata) tuple.
            
        Returns
        -------
        sequences : np.ndarray or list
            Generated sequences.
        """
        xp = self._xp
        
        # Use uint8 for minimal memory (values 0-19 fit in 1 byte vs 8 bytes for int64)
        indices = self._rng.choice(20, size=(n, length), p=self._probs).astype(xp.uint8)
        
        if encoding == "index":
            result = indices if not self.use_gpu else cp.asnumpy(indices)
        elif encoding == "onehot":
            result = self._to_onehot(indices, n, length)
        elif encoding == "string":
            if self.use_gpu:
                indices = cp.asnumpy(indices)
            result = [''.join(self.IDX_TO_AA[idx] for idx in seq) for seq in indices]
        else:
            raise ValueError(f"Unknown encoding: {encoding}")
        
        if return_metadata:
            metadata = ProteinMetadata(
                length=length,
                seed=self.seed
            )
            return result, metadata
        
        return result
    
    def _to_onehot(
        self, 
        indices: np.ndarray, 
        n: int, 
        length: int,
        dtype: np.dtype = np.float32
    ) -> np.ndarray:
        """
        Convert index encoding to one-hot encoding.
        
        Returns float32 by default for ML framework compatibility.
        For memory-efficient storage, use dtype=np.uint8.
        """
        xp = self._xp
        onehot = xp.zeros((n, length, 20), dtype=dtype)
        
        batch_idx = xp.arange(n)[:, None]
        pos_idx = xp.arange(length)[None, :]
        onehot[batch_idx, pos_idx, indices] = 1
        
        if self.use_gpu:
            return cp.asnumpy(onehot)
        return onehot
    
    def generate_with_properties(
        self,
        n: int,
        length: int,
        target_hydrophobicity: Optional[float] = None,
        encoding: Literal["index", "onehot", "string"] = "index"
    ) -> np.ndarray:
        """
        Generate sequences with target biophysical properties.
        
        Parameters
        ----------
        n : int
            Number of sequences.
        length : int
            Sequence length.
        target_hydrophobicity : float, optional
            Target mean hydrophobicity (-4.5 to 4.5 scale).
            Adjusts amino acid probabilities to bias toward target.
        encoding : str
            Output encoding format.
            
        Returns
        -------
        sequences : np.ndarray
            Generated sequences biased toward target properties.
        """
        if target_hydrophobicity is not None:
            # Adjust probabilities based on target hydrophobicity
            hydro_values = np.array([self.HYDROPHOBICITY[aa] for aa in AMINO_ACIDS])
            
            # Use softmax-style weighting
            if target_hydrophobicity > 0:
                weights = np.exp(hydro_values / 2)
            else:
                weights = np.exp(-hydro_values / 2)
            
            adjusted_probs = self._probs * weights
            adjusted_probs /= adjusted_probs.sum()
            
            # Temporarily swap probabilities
            old_probs = self._probs
            self._probs = adjusted_probs
            result = self.generate(n, length, encoding)
            self._probs = old_probs
            return result
        
        return self.generate(n, length, encoding)
