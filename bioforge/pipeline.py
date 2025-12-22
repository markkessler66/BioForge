"""
Simulation pipeline for end-to-end sequence generation workflows.

Provides a unified interface to chain generators, evolutionary models,
and noise layers into complete simulation pipelines with full provenance.
"""

import numpy as np
from typing import Optional, List, Dict, Any, Union, Callable, Tuple
from dataclasses import dataclass, field
from enum import Enum

from bioforge.generators.dna import DNAGenerator
from bioforge.generators.protein import ProteinGenerator
from bioforge.models.evolution import SubstitutionModel, JC69, K80, HKY85, GTR
from bioforge.models.rates import SiteRates, GammaRates
from bioforge.models.indels import IndelModel, IndelEvent
from bioforge.models.noise import NoiseLayer, SequencingErrorModel, MissingDataModel


class PipelineStage(Enum):
    """Stages in the simulation pipeline."""
    GENERATE = "generate"
    EVOLVE = "evolve"
    INDELS = "indels"
    NOISE = "noise"
    CUSTOM = "custom"


@dataclass
class StageResult:
    """Result from a single pipeline stage."""
    stage: PipelineStage
    data: np.ndarray
    metadata: Dict[str, Any] = field(default_factory=dict)
    

@dataclass
class PipelineResult:
    """Complete result from pipeline execution."""
    sequences: np.ndarray
    labels: Optional[np.ndarray] = None
    stage_history: List[StageResult] = field(default_factory=list)
    ancestral: Optional[np.ndarray] = None
    mutation_positions: Optional[List[np.ndarray]] = None
    indel_events: Optional[List[List[IndelEvent]]] = None
    
    @property
    def n_sequences(self) -> int:
        return len(self.sequences)
    
    @property
    def sequence_length(self) -> int:
        if len(self.sequences) == 0:
            return 0
        return len(self.sequences[0]) if isinstance(self.sequences[0], np.ndarray) else self.sequences.shape[1]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "sequences": self.sequences,
            "labels": self.labels,
            "n_sequences": self.n_sequences,
            "sequence_length": self.sequence_length,
            "n_stages": len(self.stage_history),
        }


class SimulationPipeline:
    """
    Unified pipeline for end-to-end sequence simulation.
    
    Chains together generators, evolutionary models, and noise models
    into complete workflows with full tracking and reproducibility.
    
    Example
    -------
    >>> from bioforge.pipeline import SimulationPipeline
    >>> from bioforge.models import HKY85, GammaRates, IndelModel
    >>> 
    >>> # Build a complete simulation pipeline
    >>> pipeline = (
    ...     SimulationPipeline(seed=42)
    ...     .generate(n=1000, length=200, gc_content=0.5)
    ...     .evolve(HKY85(kappa=2.0), branch_length=0.1)
    ...     .with_rate_variation(GammaRates(alpha=0.5, n_categories=4))
    ...     .with_indels(IndelModel(insertion_rate=0.01, deletion_rate=0.01))
    ...     .add_noise(platform="illumina", error_rate=1.0)
    ... )
    >>> 
    >>> # Execute the pipeline
    >>> result = pipeline.run()
    >>> print(result.sequences.shape)  # (1000, ~200)
    >>> 
    >>> # Access intermediate results
    >>> ancestral = result.ancestral
    >>> mutations = result.mutation_positions
    """
    
    def __init__(
        self,
        seed: Optional[int] = None,
        sequence_type: str = "dna"
    ):
        """
        Initialize simulation pipeline.
        
        Parameters
        ----------
        seed : int, optional
            Master random seed for reproducibility.
        sequence_type : str
            "dna" or "protein".
        """
        self.seed = seed
        self.sequence_type = sequence_type
        self._rng = np.random.default_rng(seed)
        
        # Pipeline stages (lazy configuration)
        self._stages: List[Tuple[PipelineStage, Callable, Dict[str, Any]]] = []
        
        # Generation parameters
        self._gen_params: Optional[Dict[str, Any]] = None
        self._generator: Optional[Union[DNAGenerator, ProteinGenerator]] = None
        
        # Evolution parameters
        self._evolution_model: Optional[SubstitutionModel] = None
        self._branch_length: float = 0.1
        self._rate_model: Optional[SiteRates] = None
        
        # Indel parameters
        self._indel_model: Optional[IndelModel] = None
        
        # Noise parameters
        self._noise_layer: Optional[NoiseLayer] = None
        
        # Tree simulation
        self._tree: Optional[Dict] = None
        
        # Custom stages
        self._custom_stages: List[Callable] = []
    
    def _next_seed(self) -> int:
        """Generate next seed from master RNG."""
        return int(self._rng.integers(0, 2**31))
    
    # =========================================================================
    # Generation Stage
    # =========================================================================
    
    def generate(
        self,
        n: int,
        length: int,
        gc_content: float = 0.5,
        aa_frequencies: Optional[Dict[str, float]] = None,
        **kwargs
    ) -> "SimulationPipeline":
        """
        Configure sequence generation stage.
        
        Parameters
        ----------
        n : int
            Number of sequences to generate.
        length : int
            Length of each sequence.
        gc_content : float
            GC content for DNA (ignored for protein).
        aa_frequencies : dict, optional
            Amino acid frequencies for protein generation.
        **kwargs
            Additional generator parameters.
            
        Returns
        -------
        self
            For method chaining.
        """
        self._gen_params = {
            "n": n,
            "length": length,
            "gc_content": gc_content,
            "aa_frequencies": aa_frequencies,
            **kwargs
        }
        
        self._stages.append((
            PipelineStage.GENERATE,
            self._run_generation,
            self._gen_params.copy()
        ))
        
        return self
    
    def _run_generation(
        self,
        params: Dict[str, Any],
        previous_result: Optional[np.ndarray] = None
    ) -> StageResult:
        """Execute generation stage."""
        if self.sequence_type == "dna":
            gen = DNAGenerator(
                gc_content=params.get("gc_content", 0.5),
                seed=self._next_seed()
            )
        else:
            gen = ProteinGenerator(
                aa_frequencies=params.get("aa_frequencies"),
                seed=self._next_seed()
            )
        
        self._generator = gen
        
        sequences = gen.generate(
            n=params["n"],
            length=params["length"],
            encoding="index"
        )
        
        return StageResult(
            stage=PipelineStage.GENERATE,
            data=sequences,
            metadata={
                "n": params["n"],
                "length": params["length"],
                "gc_content": params.get("gc_content", 0.5),
            }
        )
    
    # =========================================================================
    # Evolution Stage
    # =========================================================================
    
    def evolve(
        self,
        model: Optional[SubstitutionModel] = None,
        branch_length: float = 0.1,
        track_mutations: bool = True
    ) -> "SimulationPipeline":
        """
        Configure evolutionary simulation stage.
        
        Parameters
        ----------
        model : SubstitutionModel, optional
            Substitution model (default: JC69).
        branch_length : float
            Branch length in expected substitutions per site.
        track_mutations : bool
            Track mutation positions for ground truth labels.
            
        Returns
        -------
        self
            For method chaining.
        """
        self._evolution_model = model or JC69(seed=self._next_seed())
        self._branch_length = branch_length
        
        self._stages.append((
            PipelineStage.EVOLVE,
            self._run_evolution,
            {
                "model": self._evolution_model,
                "branch_length": branch_length,
                "track_mutations": track_mutations
            }
        ))
        
        return self
    
    def _run_evolution(
        self,
        params: Dict[str, Any],
        previous_result: np.ndarray
    ) -> StageResult:
        """Execute evolution stage."""
        model = params["model"]
        branch_length = params["branch_length"]
        track = params.get("track_mutations", True)
        
        n_seqs = len(previous_result)
        evolved = np.empty_like(previous_result)
        mutation_positions = [] if track else None
        
        for i in range(n_seqs):
            evolved[i] = model.evolve_sequence(
                previous_result[i],
                branch_length
            )
            
            if track:
                # Track where mutations occurred
                mutations = np.where(previous_result[i] != evolved[i])[0]
                mutation_positions.append(mutations)
        
        return StageResult(
            stage=PipelineStage.EVOLVE,
            data=evolved,
            metadata={
                "branch_length": branch_length,
                "model": type(model).__name__,
                "mutation_positions": mutation_positions
            }
        )
    
    def with_rate_variation(
        self,
        rate_model: SiteRates
    ) -> "SimulationPipeline":
        """
        Add site-specific rate variation.
        
        Parameters
        ----------
        rate_model : SiteRates
            Rate heterogeneity model (GammaRates, InvariantSites, etc.).
            
        Returns
        -------
        self
            For method chaining.
        """
        self._rate_model = rate_model
        return self
    
    def along_tree(
        self,
        tree: Dict
    ) -> "SimulationPipeline":
        """
        Simulate evolution along a phylogenetic tree.
        
        Parameters
        ----------
        tree : dict
            Tree structure with 'children' and 'branch_length' keys.
            
        Returns
        -------
        self
            For method chaining.
        """
        self._tree = tree
        return self
    
    # =========================================================================
    # Indel Stage
    # =========================================================================
    
    def with_indels(
        self,
        model: Optional[IndelModel] = None,
        insertion_rate: float = 0.01,
        deletion_rate: float = 0.01,
        mean_length: float = 2.0
    ) -> "SimulationPipeline":
        """
        Configure indel simulation stage.
        
        Parameters
        ----------
        model : IndelModel, optional
            Custom indel model.
        insertion_rate : float
            Insertion rate if using default model.
        deletion_rate : float
            Deletion rate if using default model.
        mean_length : float
            Mean indel length if using default model.
            
        Returns
        -------
        self
            For method chaining.
        """
        if model is None:
            model = IndelModel(
                insertion_rate=insertion_rate,
                deletion_rate=deletion_rate,
                mean_length=mean_length,
                seed=self._next_seed()
            )
        
        self._indel_model = model
        
        self._stages.append((
            PipelineStage.INDELS,
            self._run_indels,
            {"model": model, "branch_length": self._branch_length}
        ))
        
        return self
    
    def _run_indels(
        self,
        params: Dict[str, Any],
        previous_result: np.ndarray
    ) -> StageResult:
        """Execute indel stage."""
        model = params["model"]
        branch_length = params.get("branch_length", 0.1)
        
        results = []
        all_events = []
        
        for seq in previous_result:
            evolved, events = model.apply_indels(
                seq,
                branch_length,
                return_events=True
            )
            results.append(evolved)
            all_events.append(events)
        
        return StageResult(
            stage=PipelineStage.INDELS,
            data=results,  # List because lengths may differ
            metadata={
                "indel_events": all_events,
                "length_changes": [len(r) - len(previous_result[0]) for r in results]
            }
        )
    
    # =========================================================================
    # Noise Stage
    # =========================================================================
    
    def add_noise(
        self,
        platform: str = "illumina",
        error_rate: float = 1.0,
        missing_rate: float = 0.02,
        gc_bias: bool = False,
        contamination: bool = False,
        layer: Optional[NoiseLayer] = None
    ) -> "SimulationPipeline":
        """
        Configure noise/error simulation stage.
        
        Parameters
        ----------
        platform : str
            Sequencing platform ("illumina", "pacbio_hifi", "nanopore", etc.).
        error_rate : float
            Error rate multiplier (1.0 = default for platform).
        missing_rate : float
            Missing data rate.
        gc_bias : bool
            Include GC-dependent coverage bias.
        contamination : bool
            Include contamination simulation.
        layer : NoiseLayer, optional
            Custom noise layer (overrides other parameters).
            
        Returns
        -------
        self
            For method chaining.
        """
        if layer is None:
            layer = NoiseLayer(
                sequencing_errors=True,
                missing_data=missing_rate > 0,
                gc_bias=gc_bias,
                contamination=contamination,
                platform=platform,
                error_rate_multiplier=error_rate,
                missing_rate=missing_rate,
                seed=self._next_seed()
            )
        
        self._noise_layer = layer
        
        self._stages.append((
            PipelineStage.NOISE,
            self._run_noise,
            {"layer": layer}
        ))
        
        return self
    
    def _run_noise(
        self,
        params: Dict[str, Any],
        previous_result: Union[np.ndarray, List[np.ndarray]]
    ) -> StageResult:
        """Execute noise stage."""
        layer = params["layer"]
        
        # Handle both array and list inputs (from indels)
        if isinstance(previous_result, list):
            results = [layer.apply(seq) for seq in previous_result]
        else:
            results = layer.apply_batch(previous_result)
        
        return StageResult(
            stage=PipelineStage.NOISE,
            data=results,
            metadata={"noise_applied": True}
        )
    
    # =========================================================================
    # Custom Stages
    # =========================================================================
    
    def add_stage(
        self,
        func: Callable[[np.ndarray], np.ndarray],
        name: str = "custom"
    ) -> "SimulationPipeline":
        """
        Add a custom processing stage.
        
        Parameters
        ----------
        func : callable
            Function that takes sequences and returns modified sequences.
        name : str
            Name for the stage.
            
        Returns
        -------
        self
            For method chaining.
        """
        def run_custom(params, previous_result):
            result = params["func"](previous_result)
            return StageResult(
                stage=PipelineStage.CUSTOM,
                data=result,
                metadata={"name": params["name"]}
            )
        
        self._stages.append((
            PipelineStage.CUSTOM,
            run_custom,
            {"func": func, "name": name}
        ))
        
        return self
    
    # =========================================================================
    # Execution
    # =========================================================================
    
    def run(self) -> PipelineResult:
        """
        Execute the simulation pipeline.
        
        Returns
        -------
        PipelineResult
            Complete results with sequences and metadata.
            
        Raises
        ------
        ValueError
            If pipeline is not properly configured.
        """
        if not self._stages:
            raise ValueError("Pipeline has no stages. Call .generate() first.")
        
        # Execute stages in order
        current_data = None
        ancestral = None
        stage_history = []
        mutation_positions = None
        indel_events = None
        
        for stage_type, stage_func, params in self._stages:
            result = stage_func(params, current_data)
            stage_history.append(result)
            current_data = result.data
            
            # Track special metadata
            if stage_type == PipelineStage.GENERATE:
                ancestral = current_data.copy() if isinstance(current_data, np.ndarray) else None
            elif stage_type == PipelineStage.EVOLVE:
                mutation_positions = result.metadata.get("mutation_positions")
            elif stage_type == PipelineStage.INDELS:
                indel_events = result.metadata.get("indel_events")
        
        # Convert list to array if all same length
        if isinstance(current_data, list):
            lengths = [len(seq) for seq in current_data]
            if len(set(lengths)) == 1:
                current_data = np.stack(current_data)
        
        return PipelineResult(
            sequences=current_data,
            stage_history=stage_history,
            ancestral=ancestral,
            mutation_positions=mutation_positions,
            indel_events=indel_events
        )
    
    def run_with_labels(
        self,
        label_func: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None
    ) -> PipelineResult:
        """
        Execute pipeline and generate labels from mutations.
        
        Parameters
        ----------
        label_func : callable, optional
            Function(ancestral, evolved) -> labels.
            Default: binary label for whether sequence has mutations.
            
        Returns
        -------
        PipelineResult
            Results with labels included.
        """
        result = self.run()
        
        if label_func is not None and result.ancestral is not None:
            labels = label_func(result.ancestral, result.sequences)
        elif result.mutation_positions is not None:
            # Default: count mutations per sequence
            labels = np.array([len(pos) for pos in result.mutation_positions])
        else:
            labels = None
        
        result.labels = labels
        return result
    
    # =========================================================================
    # Convenience Methods
    # =========================================================================
    
    def copy(self) -> "SimulationPipeline":
        """Create a copy of this pipeline with a new seed."""
        new_pipe = SimulationPipeline(
            seed=self._next_seed(),
            sequence_type=self.sequence_type
        )
        new_pipe._stages = self._stages.copy()
        return new_pipe
    
    def __repr__(self) -> str:
        stages = [s[0].value for s in self._stages]
        return f"SimulationPipeline(stages={stages}, seed={self.seed})"


# =============================================================================
# Pre-built Pipeline Templates
# =============================================================================

def phylogenetic_benchmark(
    n_sequences: int = 1000,
    sequence_length: int = 500,
    divergence: float = 0.1,
    seed: Optional[int] = None
) -> SimulationPipeline:
    """
    Pre-configured pipeline for phylogenetic benchmarking.
    
    Generates sequences evolved under HKY85 with gamma rate variation.
    
    Parameters
    ----------
    n_sequences : int
        Number of sequences.
    sequence_length : int
        Sequence length.
    divergence : float
        Average pairwise divergence (branch length * 2).
    seed : int, optional
        Random seed.
        
    Returns
    -------
    SimulationPipeline
        Configured pipeline ready to run.
    """
    from bioforge.models import HKY85, GammaRates
    
    return (
        SimulationPipeline(seed=seed)
        .generate(n=n_sequences, length=sequence_length, gc_content=0.4)
        .evolve(
            HKY85(kappa=2.0, base_frequencies=[0.3, 0.2, 0.2, 0.3]),
            branch_length=divergence / 2
        )
        .with_rate_variation(GammaRates(alpha=0.5, n_categories=4))
    )


def sequencing_simulation(
    n_sequences: int = 1000,
    sequence_length: int = 150,
    platform: str = "illumina",
    error_rate: float = 1.0,
    seed: Optional[int] = None
) -> SimulationPipeline:
    """
    Pre-configured pipeline for sequencing data simulation.
    
    Generates sequences with realistic sequencing errors.
    
    Parameters
    ----------
    n_sequences : int
        Number of sequences.
    sequence_length : int
        Sequence length.
    platform : str
        Sequencing platform.
    error_rate : float
        Error rate multiplier.
    seed : int, optional
        Random seed.
        
    Returns
    -------
    SimulationPipeline
        Configured pipeline ready to run.
    """
    return (
        SimulationPipeline(seed=seed)
        .generate(n=n_sequences, length=sequence_length, gc_content=0.5)
        .add_noise(platform=platform, error_rate=error_rate)
    )


def population_genetics_simulation(
    n_sequences: int = 100,
    sequence_length: int = 1000,
    mutation_rate: float = 0.01,
    indel_rate: float = 0.001,
    seed: Optional[int] = None
) -> SimulationPipeline:
    """
    Pre-configured pipeline for population genetics simulation.
    
    Includes substitutions and indels.
    
    Parameters
    ----------
    n_sequences : int
        Number of sequences (population size).
    sequence_length : int
        Sequence length.
    mutation_rate : float
        Substitution rate.
    indel_rate : float
        Indel rate.
    seed : int, optional
        Random seed.
        
    Returns
    -------
    SimulationPipeline
        Configured pipeline ready to run.
    """
    return (
        SimulationPipeline(seed=seed)
        .generate(n=n_sequences, length=sequence_length, gc_content=0.5)
        .evolve(JC69(), branch_length=mutation_rate)
        .with_indels(insertion_rate=indel_rate, deletion_rate=indel_rate)
    )

