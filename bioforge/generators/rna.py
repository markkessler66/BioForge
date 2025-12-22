"""
RNA sequence generation with configurable parameters.
"""

import numpy as np
from typing import Optional, Union, List, Literal
from dataclasses import dataclass

try:
    import cupy as cp
    HAS_CUDA = True
except ImportError:
    HAS_CUDA = False

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@dataclass
class RNAMetadata:
    """Metadata for generated RNA sequences."""
    length: int
    gc_content: float
    seed: Optional[int]
    mutations: Optional[List[dict]] = None


class RNAGenerator:
    """
    Generate synthetic RNA sequences with configurable parameters.
    
    Similar to DNAGenerator but uses U (uracil) instead of T (thymine).
    
    Example
    -------
    >>> gen = RNAGenerator(gc_content=0.5, seed=42)
    >>> sequences = gen.generate(n=1000, length=150)
    >>> sequences.shape
    (1000, 150)
    
    >>> # One-hot encoded for neural networks
    >>> onehot = gen.generate(n=1000, length=150, encoding="onehot")
    >>> onehot.shape
    (1000, 150, 4)
    
    >>> # As strings
    >>> strings = gen.generate(n=5, length=20, encoding="string")
    >>> print(strings[0])  # "AUCGAUCG..."
    """
    
    # RNA uses U instead of T
    NUCLEOTIDES = np.array(['A', 'C', 'G', 'U'], dtype='U1')
    NUCLEOTIDE_TO_IDX = {'A': 0, 'C': 1, 'G': 2, 'U': 3}
    
    # Mapping from DNA indices (for model compatibility)
    DNA_TO_RNA = {0: 0, 1: 1, 2: 2, 3: 3}  # A->A, C->C, G->G, T->U (same indices)
    
    # Pre-computed mutation choices
    _MUTATION_CHOICES = (
        (1, 2, 3),  # A can mutate to C, G, U
        (0, 2, 3),  # C can mutate to A, G, U
        (0, 1, 3),  # G can mutate to A, C, U
        (0, 1, 2),  # U can mutate to A, C, G
    )
    
    def __init__(
        self,
        gc_content: float = 0.5,
        seed: Optional[int] = None,
        use_gpu: bool = False
    ):
        """
        Initialize the RNA generator.
        
        Parameters
        ----------
        gc_content : float
            Target GC content (proportion of G+C bases), between 0 and 1.
        seed : int, optional
            Random seed for reproducibility.
        use_gpu : bool
            Use GPU acceleration if available.
        """
        if not 0 <= gc_content <= 1:
            raise ValueError("gc_content must be between 0 and 1")
        
        self.gc_content = gc_content
        self.seed = seed
        self.use_gpu = use_gpu and HAS_CUDA
        
        # Calculate nucleotide probabilities from GC content
        # GC content = P(G) + P(C), assuming P(G) = P(C) and P(A) = P(U)
        self._probs = self._gc_to_probs(gc_content)
        
        # Set up random generator
        if self.use_gpu:
            self._rng = cp.random.default_rng(seed)
            self._xp = cp
        else:
            self._rng = np.random.default_rng(seed)
            self._xp = np
    
    def _gc_to_probs(self, gc: float) -> np.ndarray:
        """Convert GC content to nucleotide probabilities [A, C, G, U]."""
        au_each = (1 - gc) / 2
        gc_each = gc / 2
        return np.array([au_each, gc_each, gc_each, au_each])
    
    def generate(
        self,
        n: int,
        length: int,
        encoding: Literal["index", "onehot", "string"] = "index",
        return_metadata: bool = False
    ) -> Union[np.ndarray, tuple]:
        """
        Generate synthetic RNA sequences.
        
        Parameters
        ----------
        n : int
            Number of sequences to generate.
        length : int
            Length of each sequence.
        encoding : str
            Output encoding format:
            - "index": Integer indices 0-3 (default, memory efficient)
            - "onehot": One-hot encoded (n, length, 4) for neural networks
            - "string": List of string sequences with A, C, G, U
        return_metadata : bool
            If True, return (sequences, metadata) tuple.
            
        Returns
        -------
        sequences : np.ndarray or list
            Generated sequences in specified encoding.
        metadata : RNAMetadata, optional
            Generation metadata if return_metadata=True.
        """
        xp = self._xp
        
        # Generate random indices based on nucleotide probabilities
        indices = self._rng.choice(4, size=(n, length), p=self._probs).astype(xp.uint8)
        
        # Convert to requested encoding
        if encoding == "index":
            result = indices if not self.use_gpu else cp.asnumpy(indices)
        elif encoding == "onehot":
            result = self._to_onehot(indices, n, length)
        elif encoding == "string":
            if self.use_gpu:
                indices = cp.asnumpy(indices)
            result = [''.join(self.NUCLEOTIDES[idx] for idx in seq) for seq in indices]
        else:
            raise ValueError(f"Unknown encoding: {encoding}")
        
        if return_metadata:
            metadata = RNAMetadata(
                length=length,
                gc_content=self.gc_content,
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
        """
        xp = self._xp
        onehot = xp.zeros((n, length, 4), dtype=dtype)
        
        # Advanced indexing for one-hot conversion
        batch_idx = xp.arange(n)[:, None]
        pos_idx = xp.arange(length)[None, :]
        onehot[batch_idx, pos_idx, indices] = 1
        
        if self.use_gpu:
            return cp.asnumpy(onehot)
        return onehot
    
    def to_torch(self, sequences: np.ndarray) -> "torch.Tensor":
        """Convert sequences to PyTorch tensor."""
        if not HAS_TORCH:
            raise ImportError("PyTorch not installed. Run: pip install torch")
        return torch.from_numpy(sequences)
    
    def mutate(
        self,
        sequences: np.ndarray,
        mutation_rate: float = 0.01,
        return_positions: bool = False
    ) -> Union[np.ndarray, tuple]:
        """
        Apply random point mutations to sequences.
        
        Parameters
        ----------
        sequences : np.ndarray
            Input sequences in index encoding (n, length).
        mutation_rate : float
            Probability of mutation at each position.
        return_positions : bool
            If True, also return mutation positions.
            
        Returns
        -------
        mutated : np.ndarray
            Mutated sequences.
        positions : list of arrays, optional
            Mutation positions for each sequence.
        """
        xp = self._xp
        n, length = sequences.shape
        
        # Determine which positions mutate
        mutation_mask = self._rng.random((n, length)) < mutation_rate
        
        # Generate new bases for mutated positions
        mutated = sequences.copy()
        
        for i in range(n):
            mut_positions = xp.where(mutation_mask[i])[0]
            for pos in mut_positions:
                original = mutated[i, pos]
                mutated[i, pos] = self._rng.choice(self._MUTATION_CHOICES[original])
        
        if self.use_gpu:
            mutated = cp.asnumpy(mutated)
            
        if return_positions:
            if self.use_gpu:
                mutation_mask = cp.asnumpy(mutation_mask)
            positions = [np.where(mutation_mask[i])[0] for i in range(n)]
            return mutated, positions
        
        return mutated
    
    def from_dna(
        self,
        dna_sequences: Union[np.ndarray, List[str]],
        encoding: Literal["index", "onehot", "string"] = "index"
    ) -> Union[np.ndarray, List[str]]:
        """
        Convert DNA sequences to RNA (T -> U).
        
        Parameters
        ----------
        dna_sequences : np.ndarray or list
            DNA sequences in index or string format.
        encoding : str
            Output encoding format.
            
        Returns
        -------
        rna_sequences : np.ndarray or list
            RNA sequences (identical to DNA, but T is conceptually U).
            
        Notes
        -----
        Since we use the same index encoding (0=A, 1=C, 2=G, 3=T/U),
        the numeric representation is identical. This method is primarily
        useful for string conversion where T needs to become U.
        """
        if isinstance(dna_sequences, list):
            # String format - replace T with U
            rna_strings = [seq.replace('T', 'U').replace('t', 'u') 
                          for seq in dna_sequences]
            
            if encoding == "string":
                return rna_strings
            elif encoding == "index":
                # Convert to index
                return np.array([
                    [self.NUCLEOTIDE_TO_IDX.get(base.upper(), 0) for base in seq]
                    for seq in rna_strings
                ], dtype=np.uint8)
            else:
                raise ValueError(f"Unsupported encoding for string input: {encoding}")
        else:
            # Index format - already compatible
            if encoding == "index":
                return dna_sequences.copy()
            elif encoding == "onehot":
                n, length = dna_sequences.shape
                return self._to_onehot(dna_sequences, n, length)
            elif encoding == "string":
                return [''.join(self.NUCLEOTIDES[idx] for idx in seq) 
                       for seq in dna_sequences]
            else:
                raise ValueError(f"Unknown encoding: {encoding}")
    
    def to_dna(
        self,
        rna_sequences: Union[np.ndarray, List[str]],
        encoding: Literal["index", "string"] = "index"
    ) -> Union[np.ndarray, List[str]]:
        """
        Convert RNA sequences to DNA (U -> T).
        
        Parameters
        ----------
        rna_sequences : np.ndarray or list
            RNA sequences in index or string format.
        encoding : str
            Output encoding format.
            
        Returns
        -------
        dna_sequences : np.ndarray or list
            DNA sequences.
        """
        DNA_NUCLEOTIDES = np.array(['A', 'C', 'G', 'T'], dtype='U1')
        
        if isinstance(rna_sequences, list):
            # String format - replace U with T
            dna_strings = [seq.replace('U', 'T').replace('u', 't') 
                          for seq in rna_sequences]
            
            if encoding == "string":
                return dna_strings
            elif encoding == "index":
                mapping = {'A': 0, 'C': 1, 'G': 2, 'T': 3, 'a': 0, 'c': 1, 'g': 2, 't': 3}
                return np.array([
                    [mapping.get(base, 0) for base in seq]
                    for seq in dna_strings
                ], dtype=np.uint8)
            else:
                raise ValueError(f"Unknown encoding: {encoding}")
        else:
            # Index format - already compatible
            if encoding == "index":
                return rna_sequences.copy()
            elif encoding == "string":
                return [''.join(DNA_NUCLEOTIDES[idx] for idx in seq) 
                       for seq in rna_sequences]
            else:
                raise ValueError(f"Unknown encoding: {encoding}")

