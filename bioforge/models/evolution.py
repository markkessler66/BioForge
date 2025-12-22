"""
Evolutionary substitution models for realistic sequence simulation.
"""

import numpy as np
from abc import ABC, abstractmethod
from typing import Optional
from scipy.linalg import expm


class SubstitutionModel(ABC):
    """Abstract base class for nucleotide substitution models."""
    
    # Use tuples for immutable static data
    NUCLEOTIDES = ('A', 'C', 'G', 'T')
    # frozenset for immutable set operations
    TRANSITIONS = frozenset(((0, 2), (2, 0), (1, 3), (3, 1)))  # A<->G, C<->T
    
    def __init__(self, seed: Optional[int] = None):
        self._rng = np.random.default_rng(seed)
        self._Q = self._build_rate_matrix()
        self._normalize_rate_matrix()
    
    @abstractmethod
    def _build_rate_matrix(self) -> np.ndarray:
        """Build the instantaneous rate matrix Q."""
        pass
    
    @property
    @abstractmethod
    def base_frequencies(self) -> np.ndarray:
        """Return equilibrium base frequencies."""
        pass
    
    def _normalize_rate_matrix(self):
        """Normalize Q so average substitution rate = 1."""
        pi = self.base_frequencies
        avg_rate = -np.sum(pi * np.diag(self._Q))
        if avg_rate > 0:
            self._Q /= avg_rate
    
    def transition_matrix(self, branch_length: float) -> np.ndarray:
        """
        Compute transition probability matrix P(t) = exp(Q*t).
        
        Parameters
        ----------
        branch_length : float
            Expected substitutions per site.
            
        Returns
        -------
        P : np.ndarray
            4x4 transition probability matrix.
        """
        return expm(self._Q * branch_length)
    
    def evolve_sequence(
        self,
        sequence: np.ndarray,
        branch_length: float
    ) -> np.ndarray:
        """
        Evolve a sequence along a branch.
        
        Parameters
        ----------
        sequence : np.ndarray
            Ancestral sequence (index encoded).
        branch_length : float
            Branch length in expected substitutions per site.
            
        Returns
        -------
        evolved : np.ndarray
            Evolved sequence.
        """
        P = self.transition_matrix(branch_length)
        # Use uint8 for memory efficiency (values 0-3)
        evolved = np.empty_like(sequence, dtype=np.uint8)
        
        for i, base in enumerate(sequence):
            evolved[i] = self._rng.choice(4, p=P[base])
        
        return evolved
    
    def simulate_along_tree(
        self,
        root_sequence: np.ndarray,
        tree: dict
    ) -> dict:
        """
        Simulate sequence evolution along a phylogenetic tree.
        
        Parameters
        ----------
        root_sequence : np.ndarray
            Sequence at the root.
        tree : dict
            Tree structure as nested dict with 'children' and 'branch_length'.
            Example: {'children': [{'branch_length': 0.1, 'children': []}, ...]}
            
        Returns
        -------
        sequences : dict
            Sequences at each node.
        """
        sequences = {'root': root_sequence}
        
        def traverse(node, parent_seq, node_id):
            for i, child in enumerate(node.get('children', [])):
                child_id = f"{node_id}_{i}"
                branch_len = child.get('branch_length', 0.1)
                child_seq = self.evolve_sequence(parent_seq, branch_len)
                sequences[child_id] = child_seq
                traverse(child, child_seq, child_id)
        
        traverse(tree, root_sequence, 'root')
        return sequences


class JC69(SubstitutionModel):
    """
    Jukes-Cantor (1969) model.
    
    Assumes equal base frequencies and equal substitution rates.
    Simplest nucleotide substitution model.
    """
    
    def __init__(self, seed: Optional[int] = None):
        self._base_freq = np.array([0.25, 0.25, 0.25, 0.25])
        super().__init__(seed)
    
    @property
    def base_frequencies(self) -> np.ndarray:
        return self._base_freq
    
    def _build_rate_matrix(self) -> np.ndarray:
        Q = np.ones((4, 4))
        np.fill_diagonal(Q, 0)
        for i in range(4):
            Q[i, i] = -3
        return Q


class K80(SubstitutionModel):
    """
    Kimura (1980) two-parameter model.
    
    Distinguishes between transitions (A<->G, C<->T) and 
    transversions (all other substitutions).
    
    Parameters
    ----------
    kappa : float
        Transition/transversion rate ratio. Default 2.0.
    """
    
    def __init__(self, kappa: float = 2.0, seed: Optional[int] = None):
        self.kappa = kappa
        self._base_freq = np.array([0.25, 0.25, 0.25, 0.25])
        super().__init__(seed)
    
    @property
    def base_frequencies(self) -> np.ndarray:
        return self._base_freq
    
    def _build_rate_matrix(self) -> np.ndarray:
        Q = np.ones((4, 4))
        
        for i in range(4):
            for j in range(4):
                if i != j:
                    if (i, j) in self.TRANSITIONS:
                        Q[i, j] = self.kappa
                    else:
                        Q[i, j] = 1.0
        
        for i in range(4):
            Q[i, i] = -np.sum(Q[i, :]) + Q[i, i]
        
        return Q


class HKY85(SubstitutionModel):
    """
    Hasegawa-Kishino-Yano (1985) model.
    
    Allows unequal base frequencies and different transition/transversion rates.
    
    Parameters
    ----------
    kappa : float
        Transition/transversion rate ratio.
    base_frequencies : array-like
        Equilibrium frequencies [pi_A, pi_C, pi_G, pi_T].
    """
    
    def __init__(
        self,
        kappa: float = 2.0,
        base_frequencies: Optional[np.ndarray] = None,
        seed: Optional[int] = None
    ):
        self.kappa = kappa
        self._base_freq = np.array(base_frequencies) if base_frequencies is not None \
                          else np.array([0.25, 0.25, 0.25, 0.25])
        self._base_freq = self._base_freq / self._base_freq.sum()
        super().__init__(seed)
    
    @property
    def base_frequencies(self) -> np.ndarray:
        return self._base_freq
    
    def _build_rate_matrix(self) -> np.ndarray:
        Q = np.zeros((4, 4))
        pi = self._base_freq
        
        for i in range(4):
            for j in range(4):
                if i != j:
                    rate = self.kappa if (i, j) in self.TRANSITIONS else 1.0
                    Q[i, j] = rate * pi[j]
        
        for i in range(4):
            Q[i, i] = -np.sum(Q[i, :])
        
        return Q


class GTR(SubstitutionModel):
    """
    General Time Reversible model.
    
    Most general neutral, independent, finite-sites, time-reversible model.
    
    Parameters
    ----------
    rates : array-like
        Six exchangeability parameters [AC, AG, AT, CG, CT, GT].
    base_frequencies : array-like
        Equilibrium frequencies [pi_A, pi_C, pi_G, pi_T].
    """
    
    def __init__(
        self,
        rates: Optional[np.ndarray] = None,
        base_frequencies: Optional[np.ndarray] = None,
        seed: Optional[int] = None
    ):
        self.rates = np.array(rates) if rates is not None \
                     else np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        self._base_freq = np.array(base_frequencies) if base_frequencies is not None \
                          else np.array([0.25, 0.25, 0.25, 0.25])
        self._base_freq = self._base_freq / self._base_freq.sum()
        super().__init__(seed)
    
    @property
    def base_frequencies(self) -> np.ndarray:
        return self._base_freq
    
    def _build_rate_matrix(self) -> np.ndarray:
        Q = np.zeros((4, 4))
        pi = self._base_freq
        
        # Rate indices: AC=0, AG=1, AT=2, CG=3, CT=4, GT=5
        rate_idx = {
            (0, 1): 0, (1, 0): 0,  # A-C
            (0, 2): 1, (2, 0): 1,  # A-G
            (0, 3): 2, (3, 0): 2,  # A-T
            (1, 2): 3, (2, 1): 3,  # C-G
            (1, 3): 4, (3, 1): 4,  # C-T
            (2, 3): 5, (3, 2): 5,  # G-T
        }
        
        for i in range(4):
            for j in range(4):
                if i != j:
                    Q[i, j] = self.rates[rate_idx[(i, j)]] * pi[j]
        
        for i in range(4):
            Q[i, i] = -np.sum(Q[i, :])
        
        return Q
