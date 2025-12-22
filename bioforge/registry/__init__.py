"""
bioforge.registry - Dataset reproducibility and tracking.

Provides infrastructure for:
- Capturing simulation configurations for exact reproducibility
- Tracking provenance (versions, environment, timestamps)
- Content-addressable storage with deduplication
- Named versioning for human-readable dataset references

Quick Start
-----------
>>> from bioforge import DNAGenerator
>>> from bioforge.registry import tracked, load, reproduce
>>>
>>> # Generate with automatic tracking
>>> gen = DNAGenerator(gc_content=0.5, seed=42)
>>> with tracked(name="my_dataset", version="1.0") as session:
...     sequences = gen.generate(n=1000, length=150)
...     session.save(sequences)
>>>
>>> # Later: retrieve by name
>>> dataset = load("my_dataset/1.0")
>>> sequences = dataset.data
>>>
>>> # Or reproduce from scratch using the config
>>> new_sequences = reproduce(dataset.config)
"""

from contextlib import contextmanager
from pathlib import Path
from typing import Optional, Union, Dict, Any, List
import numpy as np

from .config import (
    SimulationConfig,
    Provenance,
    ModelConfig,
    DatasetInfo,
)
from .storage import LocalStorage, StorageStats
from .registry import DatasetRegistry


# Module-level default registry (lazy initialization)
_default_registry: Optional[DatasetRegistry] = None


def get_registry(
    db_path: Union[str, Path] = "~/.bioforge/registry.db"
) -> DatasetRegistry:
    """
    Get the default registry, creating it if necessary.
    
    Parameters
    ----------
    db_path : str or Path
        Path to registry database.
    """
    global _default_registry
    
    if _default_registry is None:
        _default_registry = DatasetRegistry(db_path)
    
    return _default_registry


def set_registry(registry: DatasetRegistry):
    """Set a custom registry as the default."""
    global _default_registry
    _default_registry = registry


class TrackedSession:
    """
    Context manager for tracked dataset generation.
    
    Captures configuration and provenance, then registers
    the dataset when save() is called.
    
    Example
    -------
    >>> with tracked(name="experiment", version="1.0") as session:
    ...     # Configure your generators
    ...     session.set_generator("DNAGenerator", {"gc_content": 0.5, "seed": 42})
    ...     session.set_generate_params({"n": 1000, "length": 150})
    ...     
    ...     # Generate data
    ...     gen = DNAGenerator(gc_content=0.5, seed=42)
    ...     sequences = gen.generate(n=1000, length=150)
    ...     
    ...     # Save and register
    ...     session.save(sequences)
    """
    
    def __init__(
        self,
        name: Optional[str] = None,
        version: Optional[str] = None,
        description: Optional[str] = None,
        tags: Optional[List[str]] = None,
        registry: Optional[DatasetRegistry] = None
    ):
        self.name = name
        self.version = version
        self.description = description
        self.tags = tags or []
        self.registry = registry or get_registry()
        
        # Config building state
        self._generator: Optional[str] = None
        self._generator_params: Dict[str, Any] = {}
        self._generate_params: Dict[str, Any] = {}
        self._seed: Optional[int] = None
        self._models: List[ModelConfig] = []
        
        # Capture provenance at session start
        self._provenance = Provenance.capture()
        
        # Result tracking
        self._hash_id: Optional[str] = None
        self._saved = False
    
    def set_generator(
        self,
        generator: str,
        params: Dict[str, Any],
        seed: Optional[int] = None
    ):
        """
        Set the generator configuration.
        
        Parameters
        ----------
        generator : str
            Generator class name (e.g., "DNAGenerator").
        params : dict
            Constructor parameters.
        seed : int, optional
            Random seed (extracted from params if not provided).
        """
        self._generator = generator
        self._generator_params = params.copy()
        
        # Extract seed from params if present
        if seed is not None:
            self._seed = seed
        elif "seed" in params:
            self._seed = params["seed"]
    
    def set_generate_params(self, params: Dict[str, Any]):
        """Set parameters passed to .generate() method."""
        self._generate_params = params.copy()
    
    def add_model(
        self,
        model_type: str,
        module: str,
        parameters: Dict[str, Any]
    ):
        """
        Add an evolutionary model to the configuration.
        
        Parameters
        ----------
        model_type : str
            Model class name (e.g., "GammaRates").
        module : str
            Module path (e.g., "bioforge.models.rates").
        parameters : dict
            Model constructor parameters.
        """
        self._models.append(ModelConfig(
            model_type=model_type,
            module=module,
            parameters=parameters
        ))
    
    def _build_config(self) -> SimulationConfig:
        """Build SimulationConfig from collected parameters."""
        if self._generator is None:
            raise ValueError("Generator not set. Call set_generator() first.")
        if self._seed is None:
            raise ValueError("Seed not set. Provide seed in set_generator().")
        
        return SimulationConfig(
            generator=self._generator,
            generator_params=self._generator_params,
            generate_params=self._generate_params,
            seed=self._seed,
            models=self._models,
            description=self.description,
            tags=self.tags
        )
    
    def save(
        self,
        data: Union[np.ndarray, Dict[str, np.ndarray]],
        config: Optional[SimulationConfig] = None
    ) -> str:
        """
        Save data and register in the registry.
        
        Parameters
        ----------
        data : np.ndarray or dict
            Generated data to save.
        config : SimulationConfig, optional
            Explicit config. If not provided, builds from set_* calls.
            
        Returns
        -------
        str
            Content hash ID of the registered dataset.
        """
        if config is None:
            config = self._build_config()
        
        hash_id = config.content_hash()
        
        # Check if already exists
        if self.registry.exists(hash_id):
            existing = self.registry.get(hash_id)
            self._hash_id = hash_id
            self._saved = True
            return hash_id
        
        # Store the data
        path = self.registry.storage.store(data, hash_id)
        size_bytes = path.stat().st_size
        
        # Register in database
        self.registry.register(
            config=config,
            provenance=self._provenance,
            size_bytes=size_bytes,
            storage_path=str(path),
            name=self.name,
            version=self.version,
            tags=self.tags
        )
        
        self._hash_id = hash_id
        self._saved = True
        
        return hash_id
    
    @property
    def hash_id(self) -> Optional[str]:
        """Get the hash ID after saving."""
        return self._hash_id
    
    def __enter__(self) -> "TrackedSession":
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        # Could add cleanup or validation here
        pass


@contextmanager
def tracked(
    name: Optional[str] = None,
    version: Optional[str] = None,
    description: Optional[str] = None,
    tags: Optional[List[str]] = None,
    registry: Optional[DatasetRegistry] = None
):
    """
    Context manager for tracked dataset generation.
    
    Parameters
    ----------
    name : str, optional
        Human-readable name for the dataset.
    version : str, optional
        Version string (required if name is provided).
    description : str, optional
        Description of the dataset.
    tags : list of str, optional
        Tags for categorization.
    registry : DatasetRegistry, optional
        Registry to use. Uses default if not provided.
        
    Yields
    ------
    TrackedSession
        Session object for configuration and saving.
        
    Example
    -------
    >>> with tracked(name="benchmark", version="1.0") as session:
    ...     session.set_generator("DNAGenerator", {"gc_content": 0.5, "seed": 42})
    ...     session.set_generate_params({"n": 1000, "length": 150})
    ...     
    ...     gen = DNAGenerator(gc_content=0.5, seed=42)
    ...     data = gen.generate(n=1000, length=150)
    ...     session.save(data)
    """
    session = TrackedSession(
        name=name,
        version=version,
        description=description,
        tags=tags,
        registry=registry
    )
    yield session


class LoadedDataset:
    """
    A loaded dataset with metadata and lazy data access.
    
    Attributes
    ----------
    info : DatasetInfo
        Full metadata including config and provenance.
    config : SimulationConfig
        Simulation configuration.
    provenance : Provenance
        Environment info at generation time.
    """
    
    def __init__(
        self,
        info: DatasetInfo,
        storage: LocalStorage
    ):
        self.info = info
        self._storage = storage
        self._data: Optional[np.ndarray] = None
    
    @property
    def config(self) -> SimulationConfig:
        """Get simulation configuration."""
        return self.info.config
    
    @property
    def provenance(self) -> Provenance:
        """Get provenance information."""
        return self.info.provenance
    
    @property
    def hash_id(self) -> str:
        """Get content hash."""
        return self.info.hash_id
    
    @property
    def aliases(self) -> List[str]:
        """Get human-readable aliases."""
        return self.info.aliases
    
    @property
    def data(self) -> np.ndarray:
        """
        Load and return the dataset (lazy loading).
        
        Data is cached after first access.
        """
        if self._data is None:
            self._data = self._storage.load(self.info.hash_id)
        return self._data
    
    def __repr__(self) -> str:
        aliases = ", ".join(self.aliases) if self.aliases else "no aliases"
        return (
            f"LoadedDataset(hash={self.info.short_hash}, "
            f"size={self.info.size_human}, {aliases})"
        )


def load(
    identifier: str,
    registry: Optional[DatasetRegistry] = None
) -> LoadedDataset:
    """
    Load a dataset by hash or alias.
    
    Parameters
    ----------
    identifier : str
        Content hash (or prefix) or "name/version" alias.
    registry : DatasetRegistry, optional
        Registry to use.
        
    Returns
    -------
    LoadedDataset
        Loaded dataset with metadata.
        
    Raises
    ------
    KeyError
        If dataset not found.
        
    Example
    -------
    >>> dataset = load("my_experiment/1.0")
    >>> sequences = dataset.data
    >>> print(dataset.config.seed)
    """
    reg = registry or get_registry()
    
    info = reg.get(identifier)
    if info is None:
        raise KeyError(f"Dataset not found: {identifier}")
    
    return LoadedDataset(info, reg.storage)


def reproduce(
    config: Union[SimulationConfig, str, Path],
    registry: Optional[DatasetRegistry] = None
) -> np.ndarray:
    """
    Reproduce a dataset from its configuration.
    
    Re-runs the simulation with the exact same parameters.
    
    Parameters
    ----------
    config : SimulationConfig, str, or Path
        Configuration object, or path to config file.
    registry : DatasetRegistry, optional
        Registry to look up identifier if string.
        
    Returns
    -------
    np.ndarray
        Regenerated data.
        
    Example
    -------
    >>> # From a loaded dataset
    >>> dataset = load("my_experiment/1.0")
    >>> new_data = reproduce(dataset.config)
    >>> 
    >>> # From a config file
    >>> new_data = reproduce("config.yaml")
    """
    # Handle different input types
    if isinstance(config, (str, Path)):
        path = Path(config)
        if path.exists():
            # It's a file path
            config = SimulationConfig.load(path)
        else:
            # It's an identifier - look up in registry
            reg = registry or get_registry()
            info = reg.get(str(config))
            if info is None:
                raise KeyError(f"Dataset not found: {config}")
            config = info.config
    
    # Import generators dynamically
    generator_name = config.generator
    
    if generator_name == "DNAGenerator":
        from bioforge.generators import DNAGenerator
        gen_class = DNAGenerator
    elif generator_name == "ProteinGenerator":
        from bioforge.generators import ProteinGenerator
        gen_class = ProteinGenerator
    else:
        raise ValueError(f"Unknown generator: {generator_name}")
    
    # Create generator with stored parameters
    gen = gen_class(**config.generator_params)
    
    # Generate with stored parameters
    return gen.generate(**config.generate_params)


def list_datasets(
    tag: Optional[str] = None,
    name: Optional[str] = None,
    generator: Optional[str] = None,
    limit: int = 100,
    registry: Optional[DatasetRegistry] = None
) -> List[DatasetInfo]:
    """
    List registered datasets.
    
    Parameters
    ----------
    tag : str, optional
        Filter by tag.
    name : str, optional
        Filter by alias name.
    generator : str, optional
        Filter by generator type.
    limit : int
        Maximum results.
    registry : DatasetRegistry, optional
        Registry to use.
        
    Returns
    -------
    list of DatasetInfo
        Matching datasets.
    """
    reg = registry or get_registry()
    return reg.list(tag=tag, name=name, generator=generator, limit=limit)


def export_config(
    identifier: str,
    path: Union[str, Path],
    format: str = "auto",
    registry: Optional[DatasetRegistry] = None
) -> Path:
    """
    Export a dataset's configuration to a file.
    
    Parameters
    ----------
    identifier : str
        Hash or alias of dataset.
    path : str or Path
        Output file path.
    format : str
        "json", "yaml", or "auto".
    registry : DatasetRegistry, optional
        Registry to use.
        
    Returns
    -------
    Path
        Path to saved config file.
    """
    reg = registry or get_registry()
    
    info = reg.get(identifier)
    if info is None:
        raise KeyError(f"Dataset not found: {identifier}")
    
    path = Path(path)
    info.config.save(path, format=format)
    
    return path


__all__ = [
    # Core classes
    "SimulationConfig",
    "Provenance",
    "ModelConfig",
    "DatasetInfo",
    "DatasetRegistry",
    "LocalStorage",
    "StorageStats",
    # High-level API
    "tracked",
    "TrackedSession",
    "load",
    "LoadedDataset",
    "reproduce",
    "list_datasets",
    "export_config",
    # Registry management
    "get_registry",
    "set_registry",
]

