"""
DNA sequence generation with configurable parameters.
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
class SequenceMetadata:
    """Metadata for generated sequences."""
    length: int
    gc_content: float
    seed: Optional[int]
    mutations: Optional[List[dict]] = None


class DNAGenerator:
    """
    Generate synthetic DNA sequences with configurable parameters.
    
    Supports CPU (NumPy) and GPU (CuPy) backends for high-throughput generation.
    
    Example
    -------
    >>> gen = DNAGenerator(gc_content=0.5, seed=42)
    >>> sequences = gen.generate(n=1000, length=150)
    >>> sequences.shape
    (1000, 150)
    
    >>> # One-hot encoded for ML
    >>> onehot = gen.generate(n=1000, length=150, encoding="onehot")
    >>> onehot.shape
    (1000, 150, 4)
    """
    
    NUCLEOTIDES = np.array(['A', 'C', 'G', 'T'], dtype='U1')
    NUCLEOTIDE_TO_IDX = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
    
    # Pre-computed mutation choices: for each base, the 3 other bases it can mutate to
    # Avoids list allocation in hot loop
    _MUTATION_CHOICES = (
        (1, 2, 3),  # A can mutate to C, G, T
        (0, 2, 3),  # C can mutate to A, G, T
        (0, 1, 3),  # G can mutate to A, C, T
        (0, 1, 2),  # T can mutate to A, C, G
    )
    
    def __init__(
        self,
        gc_content: float = 0.5,
        seed: Optional[int] = None,
        use_gpu: bool = False
    ):
        """
        Initialize the DNA generator.
        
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
        # GC content = P(G) + P(C), assuming P(G) = P(C) and P(A) = P(T)
        self._probs = self._gc_to_probs(gc_content)
        
        # Set up random generator
        if self.use_gpu:
            self._rng = cp.random.default_rng(seed)
            self._xp = cp
        else:
            self._rng = np.random.default_rng(seed)
            self._xp = np
    
    def _gc_to_probs(self, gc: float) -> np.ndarray:
        """Convert GC content to nucleotide probabilities [A, C, G, T]."""
        at_each = (1 - gc) / 2
        gc_each = gc / 2
        return np.array([at_each, gc_each, gc_each, at_each])
    
    def generate(
        self,
        n: int,
        length: int,
        encoding: Literal["index", "onehot", "string"] = "index",
        return_metadata: bool = False
    ) -> Union[np.ndarray, tuple]:
        """
        Generate synthetic DNA sequences.
        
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
            - "string": List of string sequences
        return_metadata : bool
            If True, return (sequences, metadata) tuple.
            
        Returns
        -------
        sequences : np.ndarray or list
            Generated sequences in specified encoding.
        metadata : SequenceMetadata, optional
            Generation metadata if return_metadata=True.
        """
        xp = self._xp
        
        # Generate random indices based on nucleotide probabilities
        # Use uint8 for minimal memory footprint (values 0-3 fit in 1 byte vs 8 bytes for int64)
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
            metadata = SequenceMetadata(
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
        For memory-efficient storage, use dtype=np.uint8.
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
        
        # Generate new bases for mutated positions (different from original)
        # For each position, pick from the 3 other nucleotides
        mutated = sequences.copy()
        
        for i in range(n):
            mut_positions = xp.where(mutation_mask[i])[0]
            for pos in mut_positions:
                original = mutated[i, pos]
                # Pick a different nucleotide using pre-computed choices (avoids list allocation)
                mutated[i, pos] = self._rng.choice(self._MUTATION_CHOICES[original])
        
        if self.use_gpu:
            mutated = cp.asnumpy(mutated)
            
        if return_positions:
            if self.use_gpu:
                mutation_mask = cp.asnumpy(mutation_mask)
            positions = [np.where(mutation_mask[i])[0] for i in range(n)]
            return mutated, positions
        
        return mutated


class SequenceEvolver:
    """
    Evolve sequences along a phylogenetic tree with realistic mutation models.
    
    Implements common substitution models:
    - JC69 (Jukes-Cantor): Equal substitution rates
    - K80 (Kimura): Different transition/transversion rates
    - HKY85: Unequal base frequencies + transition/transversion bias
    """
    
    # Use frozenset for immutable set (hashable, signals immutability)
    TRANSITIONS = frozenset(((0, 2), (2, 0), (1, 3), (3, 1)))  # A<->G, C<->T
    
    def __init__(
        self,
        model: Literal["JC69", "K80", "HKY85"] = "JC69",
        kappa: float = 2.0,
        base_frequencies: Optional[np.ndarray] = None,
        seed: Optional[int] = None
    ):
        """
        Initialize the sequence evolver.
        
        Parameters
        ----------
        model : str
            Substitution model to use.
        kappa : float
            Transition/transversion ratio (for K80 and HKY85).
        base_frequencies : array-like, optional
            Equilibrium base frequencies [A, C, G, T] (for HKY85).
        seed : int, optional
            Random seed.
        """
        self.model = model
        self.kappa = kappa
        self.base_frequencies = base_frequencies or np.array([0.25, 0.25, 0.25, 0.25])
        self._rng = np.random.default_rng(seed)
        
        # Build rate matrix
        self._Q = self._build_rate_matrix()
    
    def _build_rate_matrix(self) -> np.ndarray:
        """Build the substitution rate matrix Q."""
        Q = np.zeros((4, 4))
        pi = self.base_frequencies
        
        for i in range(4):
            for j in range(4):
                if i != j:
                    if self.model == "JC69":
                        Q[i, j] = 1.0
                    elif self.model == "K80":
                        Q[i, j] = self.kappa if (i, j) in self.TRANSITIONS else 1.0
                    elif self.model == "HKY85":
                        rate = self.kappa if (i, j) in self.TRANSITIONS else 1.0
                        Q[i, j] = rate * pi[j]
        
        # Set diagonal so rows sum to 0
        for i in range(4):
            Q[i, i] = -np.sum(Q[i, :])
        
        # Normalize so average rate = 1
        avg_rate = -np.sum(pi * np.diag(Q))
        Q /= avg_rate
        
        return Q
    
    def evolve(
        self,
        ancestor: np.ndarray,
        branch_length: float
    ) -> np.ndarray:
        """
        Evolve a sequence along a branch of given length.
        
        Parameters
        ----------
        ancestor : np.ndarray
            Ancestral sequence in index encoding.
        branch_length : float
            Expected number of substitutions per site.
            
        Returns
        -------
        descendant : np.ndarray
            Evolved sequence.
        """
        from scipy.linalg import expm
        
        # Compute transition probability matrix P = exp(Q * t)
        P = expm(self._Q * branch_length)
        
        descendant = ancestor.copy()
        
        for i, base in enumerate(ancestor):
            # Sample new base from transition probabilities
            descendant[i] = self._rng.choice(4, p=P[base])
        
        return descendant
