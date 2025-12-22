"""
Recombination models for sequence evolution.

Implements various recombination processes:
- Uniform crossover recombination
- Recombination hotspots
- Intragenic recombination
- Ancestral recombination graph (ARG) simulation
"""

import numpy as np
from typing import Optional, List, Tuple, Dict, Literal, Union
from dataclasses import dataclass, field


@dataclass
class RecombinationEvent:
    """Record of a recombination event."""
    position: int              # Breakpoint position
    parent1_id: str           # ID of first parent
    parent2_id: str           # ID of second parent  
    time: float               # Time of event
    event_type: Literal["crossover", "gene_conversion"]


@dataclass
class HaplotypeBlock:
    """A contiguous block inherited from one parent."""
    start: int
    end: int
    parent_id: str
    sequence: np.ndarray


class RecombinationMap:
    """
    Recombination rate variation along a sequence.
    
    Models non-uniform recombination with hotspots,
    coldspots, and background rates.
    
    Example
    -------
    >>> rmap = RecombinationMap.with_hotspots(
    ...     length=10000,
    ...     background_rate=1e-8,
    ...     n_hotspots=5,
    ...     hotspot_intensity=100,
    ...     seed=42
    ... )
    >>> rates = rmap.get_rates()
    """
    
    def __init__(
        self,
        rates: np.ndarray,
        positions: Optional[np.ndarray] = None,
        seed: Optional[int] = None
    ):
        """
        Initialize recombination map.
        
        Parameters
        ----------
        rates : np.ndarray
            Recombination rate at each position (or interval).
        positions : np.ndarray, optional
            Position boundaries. If None, assumes rates is per-site.
        seed : int, optional
            Random seed.
        """
        self.rates = np.array(rates, dtype=np.float64)
        self.positions = positions
        self._rng = np.random.default_rng(seed)
        
        # Compute cumulative map for efficient sampling
        self._cumulative = np.cumsum(self.rates)
        self._total_rate = self._cumulative[-1]
    
    @classmethod
    def uniform(
        cls,
        length: int,
        rate: float = 1e-8,
        seed: Optional[int] = None
    ) -> "RecombinationMap":
        """Create uniform recombination map."""
        rates = np.full(length, rate, dtype=np.float64)
        return cls(rates, seed=seed)
    
    @classmethod
    def with_hotspots(
        cls,
        length: int,
        background_rate: float = 1e-8,
        n_hotspots: int = 10,
        hotspot_intensity: float = 50.0,
        hotspot_width: int = 2000,
        seed: Optional[int] = None
    ) -> "RecombinationMap":
        """
        Create recombination map with hotspots.
        
        Parameters
        ----------
        length : int
            Sequence length.
        background_rate : float
            Background recombination rate.
        n_hotspots : int
            Number of recombination hotspots.
        hotspot_intensity : float
            Fold increase in rate at hotspot centers.
        hotspot_width : int
            Width of hotspot region (Gaussian SD).
        seed : int, optional
            Random seed.
        """
        rng = np.random.default_rng(seed)
        rates = np.full(length, background_rate, dtype=np.float64)
        
        # Place hotspots at random positions
        hotspot_centers = rng.choice(length, size=n_hotspots, replace=False)
        
        for center in hotspot_centers:
            # Gaussian-shaped hotspot
            positions = np.arange(length)
            intensity = hotspot_intensity * np.exp(
                -0.5 * ((positions - center) / hotspot_width) ** 2
            )
            rates += background_rate * intensity
        
        return cls(rates, seed=seed)
    
    @classmethod
    def from_genetic_map(
        cls,
        positions: np.ndarray,
        genetic_distances: np.ndarray,
        sequence_length: int,
        seed: Optional[int] = None
    ) -> "RecombinationMap":
        """
        Create map from empirical genetic map data.
        
        Parameters
        ----------
        positions : np.ndarray
            Physical positions (bp).
        genetic_distances : np.ndarray
            Cumulative genetic distances (cM or Morgans).
        sequence_length : int
            Total sequence length.
        seed : int, optional
            Random seed.
        """
        # Interpolate to per-site rates
        rates = np.zeros(sequence_length, dtype=np.float64)
        
        # Convert genetic distances to rates (derivative)
        for i in range(len(positions) - 1):
            start = int(positions[i])
            end = int(positions[i + 1])
            interval_rate = (genetic_distances[i + 1] - genetic_distances[i]) / (end - start)
            rates[start:end] = interval_rate
        
        return cls(rates, seed=seed)
    
    def get_rates(self) -> np.ndarray:
        """Return rate array."""
        return self.rates.copy()
    
    @property
    def total_map_length(self) -> float:
        """Total genetic map length."""
        return self._total_rate
    
    def sample_breakpoints(self, n_events: int) -> np.ndarray:
        """
        Sample breakpoint positions weighted by local rates.
        
        Parameters
        ----------
        n_events : int
            Number of breakpoints to sample.
            
        Returns
        -------
        positions : np.ndarray
            Sorted breakpoint positions.
        """
        if n_events == 0 or self._total_rate == 0:
            return np.array([], dtype=np.int64)
        
        # Sample uniformly on cumulative map, then invert
        uniform_samples = self._rng.uniform(0, self._total_rate, size=n_events)
        positions = np.searchsorted(self._cumulative, uniform_samples)
        
        return np.sort(positions)


class Recombinator:
    """
    Simulate recombination between sequences.
    
    Implements crossover recombination and gene conversion.
    
    Example
    -------
    >>> rec = Recombinator(rate=1e-8, seed=42)
    >>> child = rec.recombine(parent1, parent2)
    """
    
    def __init__(
        self,
        rate: float = 1e-8,
        recombination_map: Optional[RecombinationMap] = None,
        gene_conversion_rate: float = 0.0,
        gene_conversion_tract_length: int = 300,
        seed: Optional[int] = None
    ):
        """
        Initialize recombinator.
        
        Parameters
        ----------
        rate : float
            Uniform recombination rate per bp per generation.
            Ignored if recombination_map is provided.
        recombination_map : RecombinationMap, optional
            Position-specific recombination rates.
        gene_conversion_rate : float
            Rate of gene conversion events.
        gene_conversion_tract_length : int
            Mean length of converted tracts.
        seed : int, optional
            Random seed.
        """
        self.rate = rate
        self.recombination_map = recombination_map
        self.gene_conversion_rate = gene_conversion_rate
        self.gene_conversion_tract_length = gene_conversion_tract_length
        self._rng = np.random.default_rng(seed)
    
    def recombine(
        self,
        parent1: np.ndarray,
        parent2: np.ndarray,
        return_events: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, List[RecombinationEvent]]]:
        """
        Generate recombinant offspring from two parents.
        
        Parameters
        ----------
        parent1, parent2 : np.ndarray
            Parental sequences (must be same length).
        return_events : bool
            If True, return list of recombination events.
            
        Returns
        -------
        child : np.ndarray
            Recombinant sequence.
        events : list, optional
            List of RecombinationEvent if return_events=True.
        """
        if len(parent1) != len(parent2):
            raise ValueError("Parents must have same length")
        
        length = len(parent1)
        
        # Determine breakpoints
        if self.recombination_map is not None:
            # Use map to determine number and position of breakpoints
            expected_events = self.recombination_map.total_map_length
            n_events = self._rng.poisson(expected_events)
            breakpoints = self.recombination_map.sample_breakpoints(n_events)
        else:
            # Uniform recombination
            expected_events = self.rate * length
            n_events = self._rng.poisson(expected_events)
            breakpoints = np.sort(self._rng.integers(0, length, size=n_events))
        
        # Remove duplicate breakpoints
        breakpoints = np.unique(breakpoints)
        
        # Build child sequence
        child = np.empty(length, dtype=parent1.dtype)
        events = []
        
        # Start with random parent
        current_parent = self._rng.integers(0, 2)
        parents = [parent1, parent2]
        parent_ids = ["parent1", "parent2"]
        
        prev_pos = 0
        for bp in breakpoints:
            # Copy from current parent up to breakpoint
            child[prev_pos:bp] = parents[current_parent][prev_pos:bp]
            
            if return_events:
                events.append(RecombinationEvent(
                    position=bp,
                    parent1_id=parent_ids[current_parent],
                    parent2_id=parent_ids[1 - current_parent],
                    time=0.0,
                    event_type="crossover"
                ))
            
            # Switch parent
            current_parent = 1 - current_parent
            prev_pos = bp
        
        # Copy remainder
        child[prev_pos:] = parents[current_parent][prev_pos:]
        
        # Apply gene conversion
        if self.gene_conversion_rate > 0:
            child = self._apply_gene_conversion(child, parent1, parent2)
        
        if return_events:
            return child, events
        return child
    
    def _apply_gene_conversion(
        self,
        child: np.ndarray,
        parent1: np.ndarray,
        parent2: np.ndarray
    ) -> np.ndarray:
        """Apply gene conversion events."""
        length = len(child)
        expected_events = self.gene_conversion_rate * length
        n_events = self._rng.poisson(expected_events)
        
        for _ in range(n_events):
            # Random tract length
            tract_len = self._rng.geometric(1.0 / self.gene_conversion_tract_length)
            tract_len = min(tract_len, length)
            
            # Random position
            start = self._rng.integers(0, length - tract_len + 1)
            end = start + tract_len
            
            # Random donor parent
            donor = parent1 if self._rng.random() < 0.5 else parent2
            
            # Apply conversion
            child[start:end] = donor[start:end]
        
        return child
    
    def recombine_multiple(
        self,
        parents: List[np.ndarray],
        n_offspring: int = 1
    ) -> List[np.ndarray]:
        """
        Generate multiple recombinant offspring from a pool of parents.
        
        Each offspring is formed by recombining two randomly chosen parents.
        """
        if len(parents) < 2:
            raise ValueError("Need at least 2 parents")
        
        offspring = []
        for _ in range(n_offspring):
            p1_idx, p2_idx = self._rng.choice(len(parents), size=2, replace=False)
            child = self.recombine(parents[p1_idx], parents[p2_idx])
            offspring.append(child)
        
        return offspring


class AncestralRecombinationGraph:
    """
    Simulate Ancestral Recombination Graph (ARG).
    
    The ARG generalizes the coalescent to allow recombination,
    creating a network of ancestry rather than a tree.
    
    Useful for:
    - Simulating linked loci
    - Understanding haplotype structure
    - Testing recombination detection methods
    
    Example
    -------
    >>> arg = AncestralRecombinationGraph(
    ...     n_samples=10,
    ...     sequence_length=10000,
    ...     recombination_rate=1e-8,
    ...     Ne=10000,
    ...     seed=42
    ... )
    >>> local_trees, breakpoints = arg.simulate()
    """
    
    def __init__(
        self,
        n_samples: int,
        sequence_length: int,
        recombination_rate: float = 1e-8,
        Ne: float = 10000,
        recombination_map: Optional[RecombinationMap] = None,
        seed: Optional[int] = None
    ):
        """
        Initialize ARG simulator.
        
        Parameters
        ----------
        n_samples : int
            Number of sampled sequences.
        sequence_length : int
            Length of sequences.
        recombination_rate : float
            Per-site per-generation recombination rate.
        Ne : float
            Effective population size.
        recombination_map : RecombinationMap, optional
            Non-uniform recombination rates.
        seed : int, optional
            Random seed.
        """
        self.n_samples = n_samples
        self.sequence_length = sequence_length
        self.recombination_rate = recombination_rate
        self.Ne = Ne
        self.recombination_map = recombination_map
        self._rng = np.random.default_rng(seed)
    
    def simulate(
        self,
        return_local_trees: bool = True
    ) -> Tuple[List[Dict], np.ndarray]:
        """
        Simulate ARG under the coalescent with recombination.
        
        Uses the sequentially Markov coalescent (SMC) approximation
        for computational efficiency.
        
        Returns
        -------
        local_trees : list of dict
            Tree topology for each non-recombining segment.
        breakpoints : np.ndarray
            Positions of recombination breakpoints.
        """
        # Initialize: n lineages, each spanning full sequence
        @dataclass
        class Lineage:
            id: int
            left: int
            right: int
            parent: Optional[int] = None
            children: List[int] = field(default_factory=list)
            time: float = 0.0
        
        lineages = [
            Lineage(id=i, left=0, right=self.sequence_length)
            for i in range(self.n_samples)
        ]
        
        nodes = {i: lineages[i] for i in range(self.n_samples)}
        next_node_id = self.n_samples
        
        current_time = 0.0
        breakpoints = []
        max_iterations = 100000  # Safeguard against infinite loops
        iteration = 0
        
        # Coalescent with recombination
        while len(lineages) > 1 and iteration < max_iterations:
            iteration += 1
            n_lineages = len(lineages)
            
            # Rate of coalescence
            coal_rate = n_lineages * (n_lineages - 1) / (4 * self.Ne)
            
            # Rate of recombination (summed over all lineages)
            total_material = sum(lin.right - lin.left for lin in lineages)
            rec_rate = self.recombination_rate * total_material
            
            total_rate = coal_rate + rec_rate
            
            # Time to next event
            wait_time = self._rng.exponential(1.0 / total_rate)
            current_time += wait_time
            
            # Determine event type
            if self._rng.random() < coal_rate / total_rate:
                # Coalescence event
                idx1, idx2 = self._rng.choice(n_lineages, size=2, replace=False)
                lin1, lin2 = lineages[idx1], lineages[idx2]
                
                # Create parent node
                parent = Lineage(
                    id=next_node_id,
                    left=min(lin1.left, lin2.left),
                    right=max(lin1.right, lin2.right),
                    children=[lin1.id, lin2.id],
                    time=current_time
                )
                nodes[next_node_id] = parent
                lin1.parent = next_node_id
                lin2.parent = next_node_id
                next_node_id += 1
                
                # Update lineages
                lineages = [l for i, l in enumerate(lineages) if i not in (idx1, idx2)]
                lineages.append(parent)
                
            else:
                # Recombination event
                # Choose lineage weighted by material (only lineages with > 1 bp)
                eligible = [(i, lin) for i, lin in enumerate(lineages) 
                            if lin.right - lin.left > 1]
                
                if not eligible:
                    # No eligible lineages for recombination, try coalescence instead
                    continue
                
                weights = np.array([lin.right - lin.left for i, lin in eligible])
                weights = weights / weights.sum()
                chosen_idx = self._rng.choice(len(eligible), p=weights)
                rec_idx, rec_lin = eligible[chosen_idx]
                
                # Choose breakpoint within this lineage
                bp = self._rng.integers(rec_lin.left + 1, rec_lin.right)
                breakpoints.append(bp)
                
                # Split into two lineages
                left_lin = Lineage(
                    id=next_node_id,
                    left=rec_lin.left,
                    right=bp,
                    time=current_time
                )
                right_lin = Lineage(
                    id=next_node_id + 1,
                    left=bp,
                    right=rec_lin.right,
                    time=current_time
                )
                nodes[next_node_id] = left_lin
                nodes[next_node_id + 1] = right_lin
                next_node_id += 2
                
                # Update lineages
                lineages = [l for i, l in enumerate(lineages) if i != rec_idx]
                lineages.extend([left_lin, right_lin])
        
        # Extract local trees for each segment
        breakpoints = np.array(sorted(set(breakpoints)))
        local_trees = self._extract_local_trees(nodes, breakpoints)
        
        return local_trees, breakpoints
    
    def _extract_local_trees(
        self,
        nodes: Dict[int, any],
        breakpoints: np.ndarray
    ) -> List[Dict]:
        """Extract tree topology for each non-recombining segment."""
        # Simplified: return segment info
        segments = []
        prev_bp = 0
        
        all_bp = np.concatenate([[0], breakpoints, [self.sequence_length]])
        
        for i in range(len(all_bp) - 1):
            segments.append({
                'start': int(all_bp[i]),
                'end': int(all_bp[i + 1]),
                'tree': None  # Would contain actual tree structure
            })
        
        return segments
    
    def get_local_tree_at(self, position: int) -> Dict:
        """Get the local tree at a specific position."""
        # This would return the tree topology at the given position
        # Simplified implementation
        return {'position': position, 'tree': None}


class IntrageneRecombination:
    """
    Intragenic recombination for phylogenetic network inference.
    
    Models recombination within genes, which creates patterns
    that violate tree-like evolution (useful for testing
    network reconstruction methods).
    """
    
    def __init__(
        self,
        recombination_rate: float = 1e-6,
        seed: Optional[int] = None
    ):
        self.recombination_rate = recombination_rate
        self._rng = np.random.default_rng(seed)
    
    def create_mosaic(
        self,
        sequences: List[np.ndarray],
        n_breakpoints: int = 2
    ) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        """
        Create a mosaic sequence from multiple parents.
        
        Used to simulate recombinant sequences with known
        parental contributions.
        
        Parameters
        ----------
        sequences : list of np.ndarray
            Parental sequences.
        n_breakpoints : int
            Number of breakpoints creating mosaic blocks.
            
        Returns
        -------
        mosaic : np.ndarray
            Mosaic sequence.
        blocks : list of (start, parent_idx)
            Block boundaries and parent assignments.
        """
        if not sequences:
            raise ValueError("Need at least one sequence")
        
        length = len(sequences[0])
        n_parents = len(sequences)
        
        # Generate breakpoints
        breakpoints = sorted(self._rng.choice(
            range(1, length),
            size=n_breakpoints,
            replace=False
        ))
        breakpoints = [0] + list(breakpoints) + [length]
        
        # Assign each block to a parent
        mosaic = np.empty(length, dtype=sequences[0].dtype)
        blocks = []
        
        for i in range(len(breakpoints) - 1):
            start, end = breakpoints[i], breakpoints[i + 1]
            parent_idx = self._rng.integers(0, n_parents)
            mosaic[start:end] = sequences[parent_idx][start:end]
            blocks.append((start, parent_idx))
        
        return mosaic, blocks

