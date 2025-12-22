"""
Population genetics models for realistic sequence simulation.

Implements:
- Coalescent simulation
- Population structure and migration
- Demographic history (bottlenecks, expansions)
- Selection (purifying, positive, balancing)
"""

import numpy as np
from typing import Optional, List, Dict, Tuple, Literal, Union
from dataclasses import dataclass, field
from enum import Enum


class SelectionType(Enum):
    """Types of natural selection."""
    NEUTRAL = "neutral"
    PURIFYING = "purifying"
    POSITIVE = "positive"
    BALANCING = "balancing"
    BACKGROUND = "background"


@dataclass
class DemographicEvent:
    """A demographic event in population history."""
    time: float                    # Time (in generations or coalescent units)
    event_type: Literal["size_change", "bottleneck", "expansion", "split", "merge", "migration_rate"]
    population: int = 0            # Which population is affected
    size: Optional[float] = None   # New population size
    target_population: Optional[int] = None  # For splits/merges
    rate: Optional[float] = None   # For migration rate changes


@dataclass
class CoalescentNode:
    """Node in a coalescent tree."""
    id: int
    time: float
    children: List[int] = field(default_factory=list)
    parent: Optional[int] = None
    population: int = 0
    is_sample: bool = False


@dataclass
class PopulationConfig:
    """Configuration for a population."""
    size: float = 10000           # Effective population size (Ne)
    growth_rate: float = 0.0      # Exponential growth rate
    sample_size: int = 0          # Number of samples from this population


class Coalescent:
    """
    Standard coalescent simulation.
    
    Simulates genealogies under the neutral coalescent model,
    with optional demographic events.
    
    Example
    -------
    >>> coal = Coalescent(n_samples=10, Ne=10000, seed=42)
    >>> tree = coal.simulate()
    >>> times = coal.get_branch_lengths(tree)
    """
    
    def __init__(
        self,
        n_samples: int,
        Ne: float = 10000,
        demographic_events: Optional[List[DemographicEvent]] = None,
        seed: Optional[int] = None
    ):
        """
        Initialize coalescent simulator.
        
        Parameters
        ----------
        n_samples : int
            Number of samples (leaves in tree).
        Ne : float
            Effective population size.
        demographic_events : list of DemographicEvent, optional
            Demographic history (size changes, bottlenecks, etc.).
        seed : int, optional
            Random seed.
        """
        self.n_samples = n_samples
        self.Ne = Ne
        self.demographic_events = sorted(
            demographic_events or [],
            key=lambda x: x.time
        )
        self._rng = np.random.default_rng(seed)
    
    def simulate(self) -> Dict[int, CoalescentNode]:
        """
        Simulate a coalescent tree.
        
        Returns
        -------
        nodes : dict
            Dictionary mapping node IDs to CoalescentNode objects.
            Samples have IDs 0 to n_samples-1.
        """
        # Initialize sample nodes
        nodes = {}
        lineages = []
        for i in range(self.n_samples):
            node = CoalescentNode(
                id=i,
                time=0.0,
                is_sample=True
            )
            nodes[i] = node
            lineages.append(i)
        
        next_id = self.n_samples
        current_time = 0.0
        current_Ne = self.Ne
        event_idx = 0
        
        while len(lineages) > 1:
            n = len(lineages)
            
            # Rate of coalescence
            coal_rate = n * (n - 1) / (4 * current_Ne)
            
            # Check for upcoming demographic events
            if event_idx < len(self.demographic_events):
                next_event = self.demographic_events[event_idx]
                time_to_event = next_event.time - current_time
            else:
                time_to_event = float('inf')
            
            # Time to next coalescence
            if coal_rate > 0:
                wait_time = self._rng.exponential(1.0 / coal_rate)
            else:
                wait_time = float('inf')
            
            if wait_time < time_to_event:
                # Coalescence happens before next event
                current_time += wait_time
                
                # Choose two lineages to coalesce
                idx1, idx2 = self._rng.choice(n, size=2, replace=False)
                child1, child2 = lineages[idx1], lineages[idx2]
                
                # Create parent node
                parent = CoalescentNode(
                    id=next_id,
                    time=current_time,
                    children=[child1, child2]
                )
                nodes[child1].parent = next_id
                nodes[child2].parent = next_id
                nodes[next_id] = parent
                next_id += 1
                
                # Update lineages
                lineages = [l for i, l in enumerate(lineages) 
                           if i not in (idx1, idx2)]
                lineages.append(parent.id)
            else:
                # Demographic event happens first
                current_time = next_event.time
                
                if next_event.event_type == "size_change":
                    current_Ne = next_event.size
                elif next_event.event_type == "bottleneck":
                    # Instantaneous size reduction
                    current_Ne = next_event.size
                elif next_event.event_type == "expansion":
                    current_Ne = next_event.size
                
                event_idx += 1
        
        return nodes
    
    def get_branch_lengths(self, nodes: Dict[int, CoalescentNode]) -> np.ndarray:
        """Extract branch lengths from coalescent tree."""
        lengths = []
        for node in nodes.values():
            if node.parent is not None:
                parent_time = nodes[node.parent].time
                lengths.append(parent_time - node.time)
        return np.array(lengths)
    
    def get_total_tree_length(self, nodes: Dict[int, CoalescentNode]) -> float:
        """Total branch length (sum over all branches)."""
        return self.get_branch_lengths(nodes).sum()
    
    def get_tmrca(self, nodes: Dict[int, CoalescentNode]) -> float:
        """Time to most recent common ancestor."""
        return max(node.time for node in nodes.values())


class StructuredCoalescent:
    """
    Coalescent with population structure.
    
    Simulates genealogies under the structured coalescent (island model),
    allowing for multiple populations with migration.
    
    Example
    -------
    >>> populations = [
    ...     PopulationConfig(size=10000, sample_size=5),
    ...     PopulationConfig(size=10000, sample_size=5),
    ... ]
    >>> migration = np.array([[0, 0.001], [0.001, 0]])
    >>> coal = StructuredCoalescent(populations, migration, seed=42)
    >>> tree = coal.simulate()
    """
    
    def __init__(
        self,
        populations: List[PopulationConfig],
        migration_matrix: np.ndarray,
        demographic_events: Optional[List[DemographicEvent]] = None,
        seed: Optional[int] = None
    ):
        """
        Initialize structured coalescent.
        
        Parameters
        ----------
        populations : list of PopulationConfig
            Configuration for each population.
        migration_matrix : np.ndarray
            Migration rates between populations. Entry [i,j] is rate
            from population i to population j (backwards in time).
        demographic_events : list of DemographicEvent, optional
            Population size changes, splits, merges.
        seed : int, optional
            Random seed.
        """
        self.populations = populations
        self.migration_matrix = np.array(migration_matrix, dtype=np.float64)
        self.n_pops = len(populations)
        self.demographic_events = sorted(
            demographic_events or [],
            key=lambda x: x.time
        )
        self._rng = np.random.default_rng(seed)
    
    def simulate(self) -> Dict[int, CoalescentNode]:
        """
        Simulate structured coalescent tree.
        
        Uses the structured coalescent with migration.
        """
        # Initialize samples in each population
        nodes = {}
        lineages_by_pop = [[] for _ in range(self.n_pops)]
        next_id = 0
        
        for pop_idx, pop in enumerate(self.populations):
            for _ in range(pop.sample_size):
                node = CoalescentNode(
                    id=next_id,
                    time=0.0,
                    population=pop_idx,
                    is_sample=True
                )
                nodes[next_id] = node
                lineages_by_pop[pop_idx].append(next_id)
                next_id += 1
        
        current_time = 0.0
        current_sizes = [pop.size for pop in self.populations]
        current_migration = self.migration_matrix.copy()
        event_idx = 0
        
        # Total lineages
        total_lineages = lambda: sum(len(l) for l in lineages_by_pop)
        
        while total_lineages() > 1:
            # Calculate rates for each event type
            
            # Coalescence rates within each population
            coal_rates = []
            for pop_idx in range(self.n_pops):
                n = len(lineages_by_pop[pop_idx])
                if n >= 2:
                    rate = n * (n - 1) / (4 * current_sizes[pop_idx])
                else:
                    rate = 0.0
                coal_rates.append(rate)
            
            # Migration rates
            mig_rates = []
            for from_pop in range(self.n_pops):
                for to_pop in range(self.n_pops):
                    if from_pop != to_pop:
                        n = len(lineages_by_pop[from_pop])
                        rate = n * current_migration[from_pop, to_pop]
                        mig_rates.append((rate, from_pop, to_pop))
            
            total_coal = sum(coal_rates)
            total_mig = sum(r[0] for r in mig_rates)
            total_rate = total_coal + total_mig
            
            if total_rate == 0:
                break
            
            # Time to next event
            wait_time = self._rng.exponential(1.0 / total_rate)
            
            # Check for demographic events
            if event_idx < len(self.demographic_events):
                next_event = self.demographic_events[event_idx]
                time_to_event = next_event.time - current_time
                
                if wait_time > time_to_event:
                    # Apply demographic event
                    current_time = next_event.time
                    self._apply_demographic_event(
                        next_event, current_sizes, current_migration,
                        lineages_by_pop
                    )
                    event_idx += 1
                    continue
            
            current_time += wait_time
            
            # Determine event type
            if self._rng.random() < total_coal / total_rate:
                # Coalescence
                # Choose population weighted by rates
                pop_idx = self._rng.choice(
                    self.n_pops,
                    p=np.array(coal_rates) / total_coal
                )
                
                # Choose two lineages
                pop_lineages = lineages_by_pop[pop_idx]
                idx1, idx2 = self._rng.choice(len(pop_lineages), size=2, replace=False)
                child1, child2 = pop_lineages[idx1], pop_lineages[idx2]
                
                # Create parent
                parent = CoalescentNode(
                    id=next_id,
                    time=current_time,
                    children=[child1, child2],
                    population=pop_idx
                )
                nodes[child1].parent = next_id
                nodes[child2].parent = next_id
                nodes[next_id] = parent
                next_id += 1
                
                # Update lineages
                lineages_by_pop[pop_idx] = [
                    l for i, l in enumerate(pop_lineages)
                    if i not in (idx1, idx2)
                ]
                lineages_by_pop[pop_idx].append(parent.id)
            else:
                # Migration
                # Choose migration event weighted by rates
                mig_probs = np.array([r[0] for r in mig_rates])
                mig_probs /= mig_probs.sum()
                event_idx_mig = self._rng.choice(len(mig_rates), p=mig_probs)
                _, from_pop, to_pop = mig_rates[event_idx_mig]
                
                # Move a lineage
                if lineages_by_pop[from_pop]:
                    lin_idx = self._rng.integers(len(lineages_by_pop[from_pop]))
                    lineage = lineages_by_pop[from_pop].pop(lin_idx)
                    lineages_by_pop[to_pop].append(lineage)
                    nodes[lineage].population = to_pop
        
        return nodes
    
    def _apply_demographic_event(
        self,
        event: DemographicEvent,
        sizes: List[float],
        migration: np.ndarray,
        lineages: List[List[int]]
    ):
        """Apply a demographic event."""
        if event.event_type == "size_change":
            sizes[event.population] = event.size
        elif event.event_type == "migration_rate":
            migration[event.population, event.target_population] = event.rate
        elif event.event_type == "merge":
            # Merge populations (backwards: split going forward)
            target = event.target_population
            source = event.population
            lineages[target].extend(lineages[source])
            lineages[source] = []


class SelectionModel:
    """
    Model selection effects on sequence evolution.
    
    Implements various selection regimes:
    - Purifying: removes deleterious mutations
    - Positive: fixes beneficial mutations
    - Balancing: maintains polymorphism
    - Background: linked selection effects
    
    Example
    -------
    >>> sel = SelectionModel(selection_type="purifying", s=-0.01, seed=42)
    >>> fitness = sel.compute_fitness(sequence, ancestral)
    """
    
    def __init__(
        self,
        selection_type: Literal["neutral", "purifying", "positive", "balancing"] = "neutral",
        s: float = 0.0,
        h: float = 0.5,
        fitness_landscape: Optional[np.ndarray] = None,
        selected_sites: Optional[np.ndarray] = None,
        seed: Optional[int] = None
    ):
        """
        Initialize selection model.
        
        Parameters
        ----------
        selection_type : str
            Type of selection.
        s : float
            Selection coefficient.
            - Purifying: s < 0 (deleterious)
            - Positive: s > 0 (beneficial)
        h : float
            Dominance coefficient (0-1).
            h=0.5 is additive, h=0 is recessive, h=1 is dominant.
        fitness_landscape : np.ndarray, optional
            Pre-defined fitness for each genotype.
        selected_sites : np.ndarray, optional
            Boolean mask for sites under selection.
        seed : int, optional
            Random seed.
        """
        self.selection_type = selection_type
        self.s = s
        self.h = h
        self.fitness_landscape = fitness_landscape
        self.selected_sites = selected_sites
        self._rng = np.random.default_rng(seed)
    
    def mutation_fitness(
        self,
        site: int,
        ancestral_state: int,
        derived_state: int
    ) -> float:
        """
        Compute fitness effect of a mutation.
        
        Returns selection coefficient for this mutation.
        """
        if self.selected_sites is not None and not self.selected_sites[site]:
            return 0.0  # Neutral at this site
        
        if self.selection_type == "neutral":
            return 0.0
        
        elif self.selection_type == "purifying":
            # Any change is deleterious
            return self.s  # s < 0
        
        elif self.selection_type == "positive":
            # Specific changes are beneficial
            return self.s  # s > 0
        
        elif self.selection_type == "balancing":
            # Fitness depends on frequency (handled elsewhere)
            return self.s
        
        return 0.0
    
    def fixation_probability(
        self,
        s: float,
        Ne: float,
        initial_freq: float = None
    ) -> float:
        """
        Probability of fixation for a mutation.
        
        Uses Kimura's diffusion approximation:
        P_fix = (1 - exp(-4*Ne*s*p)) / (1 - exp(-4*Ne*s))
        
        Parameters
        ----------
        s : float
            Selection coefficient.
        Ne : float
            Effective population size.
        initial_freq : float, optional
            Initial frequency. Default: 1/(2*Ne) for new mutation.
        """
        if initial_freq is None:
            initial_freq = 1 / (2 * Ne)
        
        if abs(s) < 1e-10:
            # Neutral case
            return initial_freq
        
        S = 4 * Ne * s
        if abs(S) > 100:
            # Avoid numerical issues
            if S > 0:
                return 1.0 if initial_freq > 0 else 0.0
            else:
                return 0.0
        
        numerator = 1 - np.exp(-S * initial_freq)
        denominator = 1 - np.exp(-S)
        
        return numerator / denominator
    
    def sample_fate(
        self,
        s: float,
        Ne: float,
        n_mutations: int = 1
    ) -> np.ndarray:
        """
        Sample whether mutations fix or are lost.
        
        Returns boolean array: True = fixed, False = lost.
        """
        p_fix = self.fixation_probability(s, Ne)
        return self._rng.random(n_mutations) < p_fix
    
    def apply_purifying_selection(
        self,
        sequence: np.ndarray,
        mutation_positions: np.ndarray,
        Ne: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Filter mutations through purifying selection.
        
        Returns sequence with only fixed mutations and
        array of fixed mutation positions.
        """
        fixed_positions = []
        
        for pos in mutation_positions:
            s_mut = self.mutation_fitness(pos, 0, 1)  # Generic mutation
            if self._rng.random() < self.fixation_probability(s_mut, Ne):
                fixed_positions.append(pos)
        
        return sequence, np.array(fixed_positions)


class DemographicModel:
    """
    Complex demographic history models.
    
    Pre-defined demographic scenarios commonly used in population genetics.
    
    Example
    -------
    >>> demo = DemographicModel.bottleneck(
    ...     Ne_ancestral=10000,
    ...     Ne_bottleneck=100,
    ...     t_bottleneck_start=100,
    ...     t_bottleneck_end=200,
    ...     Ne_current=10000
    ... )
    """
    
    @staticmethod
    def constant(Ne: float = 10000) -> List[DemographicEvent]:
        """Constant population size (no events)."""
        return []
    
    @staticmethod
    def bottleneck(
        Ne_ancestral: float = 10000,
        Ne_bottleneck: float = 100,
        t_bottleneck_start: float = 100,
        t_bottleneck_end: float = 200,
        Ne_current: float = 10000
    ) -> List[DemographicEvent]:
        """
        Population bottleneck model.
        
        Pop size: Ne_current -> Ne_bottleneck -> Ne_ancestral
        (going backwards in time)
        """
        return [
            DemographicEvent(
                time=t_bottleneck_start,
                event_type="size_change",
                size=Ne_bottleneck
            ),
            DemographicEvent(
                time=t_bottleneck_end,
                event_type="size_change",
                size=Ne_ancestral
            )
        ]
    
    @staticmethod
    def exponential_growth(
        Ne_current: float = 100000,
        Ne_ancestral: float = 10000,
        t_growth_start: float = 100
    ) -> List[DemographicEvent]:
        """
        Exponential population growth.
        
        Models recent expansion from ancestral size.
        """
        return [
            DemographicEvent(
                time=t_growth_start,
                event_type="size_change",
                size=Ne_ancestral
            )
        ]
    
    @staticmethod
    def two_population_split(
        Ne_pop1: float = 10000,
        Ne_pop2: float = 10000,
        Ne_ancestral: float = 10000,
        t_split: float = 1000,
        migration_rate: float = 0.001
    ) -> Tuple[List[PopulationConfig], np.ndarray, List[DemographicEvent]]:
        """
        Two population split model.
        
        Single ancestral population splits into two with optional migration.
        
        Returns
        -------
        populations : list of PopulationConfig
        migration_matrix : np.ndarray
        events : list of DemographicEvent
        """
        populations = [
            PopulationConfig(size=Ne_pop1),
            PopulationConfig(size=Ne_pop2)
        ]
        
        migration = np.array([
            [0, migration_rate],
            [migration_rate, 0]
        ])
        
        events = [
            DemographicEvent(
                time=t_split,
                event_type="merge",
                population=1,
                target_population=0
            ),
            DemographicEvent(
                time=t_split,
                event_type="size_change",
                population=0,
                size=Ne_ancestral
            )
        ]
        
        return populations, migration, events
    
    @staticmethod
    def out_of_africa(
        Ne_africa: float = 20000,
        Ne_europe: float = 10000,
        Ne_asia: float = 10000,
        Ne_bottleneck: float = 2000,
        t_out_of_africa: float = 2000,
        t_europe_asia_split: float = 1000
    ) -> Tuple[List[PopulationConfig], np.ndarray, List[DemographicEvent]]:
        """
        Simplified Out of Africa model with 3 populations.
        """
        populations = [
            PopulationConfig(size=Ne_africa),    # Africa
            PopulationConfig(size=Ne_europe),    # Europe  
            PopulationConfig(size=Ne_asia)       # Asia
        ]
        
        migration = np.array([
            [0, 0.0001, 0.0001],
            [0.0001, 0, 0.0002],
            [0.0001, 0.0002, 0]
        ])
        
        events = [
            # Europe and Asia merge (going back)
            DemographicEvent(
                time=t_europe_asia_split,
                event_type="merge",
                population=2,
                target_population=1
            ),
            # Bottleneck in Out of Africa population
            DemographicEvent(
                time=t_europe_asia_split,
                event_type="size_change",
                population=1,
                size=Ne_bottleneck
            ),
            # OoA population merges with Africa
            DemographicEvent(
                time=t_out_of_africa,
                event_type="merge",
                population=1,
                target_population=0
            )
        ]
        
        return populations, migration, events

