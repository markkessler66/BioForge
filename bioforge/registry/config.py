"""
Simulation configuration and provenance tracking for reproducibility.

Provides content-addressable dataset identification via SHA256 hashing
of canonical configuration representations.
"""

import hashlib
import json
import platform
import subprocess
import sys
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, List, Dict, Any, Union
import numpy as np

# Get bioforge version
try:
    from bioforge import __version__ as BIOFORGE_VERSION
except ImportError:
    BIOFORGE_VERSION = "unknown"


def _get_git_commit() -> Optional[str]:
    """Get current git commit hash if in a git repository."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode == 0:
            return result.stdout.strip()[:12]  # Short hash
    except (subprocess.SubprocessError, FileNotFoundError):
        pass
    return None


def _get_git_dirty() -> bool:
    """Check if git working directory has uncommitted changes."""
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=5
        )
        return bool(result.stdout.strip())
    except (subprocess.SubprocessError, FileNotFoundError):
        return False


@dataclass
class Provenance:
    """
    Environment and version information for reproducibility tracking.
    
    Captures everything needed to understand the execution context
    in which a dataset was generated.
    
    Attributes
    ----------
    bioforge_version : str
        Version of bioforge used.
    numpy_version : str
        NumPy version.
    python_version : str
        Python version string.
    platform : str
        OS and architecture info.
    timestamp : str
        ISO 8601 UTC timestamp of generation.
    git_commit : str, optional
        Git commit hash if run from a repository.
    git_dirty : bool
        Whether there were uncommitted changes.
    hostname : str, optional
        Machine hostname (for debugging, not used in hashing).
    """
    bioforge_version: str = field(default_factory=lambda: BIOFORGE_VERSION)
    numpy_version: str = field(default_factory=lambda: np.__version__)
    python_version: str = field(default_factory=lambda: sys.version.split()[0])
    platform_info: str = field(default_factory=lambda: f"{platform.system()}-{platform.machine()}")
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    git_commit: Optional[str] = field(default_factory=_get_git_commit)
    git_dirty: bool = field(default_factory=_get_git_dirty)
    hostname: Optional[str] = field(default_factory=lambda: platform.node())
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Provenance":
        """Create from dictionary."""
        return cls(**data)
    
    def to_json(self, indent: int = 2) -> str:
        """Serialize to JSON string."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)
    
    @classmethod
    def from_json(cls, json_str: str) -> "Provenance":
        """Deserialize from JSON string."""
        return cls.from_dict(json.loads(json_str))
    
    @classmethod
    def capture(cls) -> "Provenance":
        """Capture current environment provenance."""
        return cls()


@dataclass
class ModelConfig:
    """
    Configuration for an evolutionary model component.
    
    Captures the type and parameters of models like substitution,
    indels, rate heterogeneity, etc.
    """
    model_type: str              # e.g., "GammaRates", "IndelModel", "JC69"
    module: str                  # e.g., "bioforge.models.rates"
    parameters: Dict[str, Any]   # Constructor arguments
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelConfig":
        return cls(**data)


@dataclass
class SimulationConfig:
    """
    Complete specification of a simulation for reproducibility.
    
    Captures all parameters needed to exactly reproduce a dataset:
    generator type, all constructor and method arguments, 
    evolutionary models applied, and the random seed.
    
    The content_hash() method produces a deterministic identifier
    based on the simulation parameters (excluding provenance).
    
    Example
    -------
    >>> config = SimulationConfig(
    ...     generator="DNAGenerator",
    ...     generator_params={"gc_content": 0.5},
    ...     generate_params={"n": 1000, "length": 150, "encoding": "index"},
    ...     seed=42
    ... )
    >>> config.content_hash()
    'a3f2b8c9...'
    
    >>> # Later, reproduce exactly
    >>> from bioforge.registry import reproduce
    >>> sequences = reproduce(config)
    """
    # Generator specification
    generator: str                          # Class name: "DNAGenerator", "ProteinGenerator"
    generator_params: Dict[str, Any]        # Constructor arguments
    generate_params: Dict[str, Any]         # Arguments to .generate() method
    
    # Random state
    seed: int
    
    # Optional evolutionary models applied
    models: List[ModelConfig] = field(default_factory=list)
    
    # Metadata (not included in content hash)
    description: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    
    def to_dict(self, include_metadata: bool = True) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        data = {
            "generator": self.generator,
            "generator_params": self.generator_params,
            "generate_params": self.generate_params,
            "seed": self.seed,
            "models": [m.to_dict() for m in self.models],
        }
        if include_metadata:
            data["description"] = self.description
            data["tags"] = self.tags
        return data
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SimulationConfig":
        """Create from dictionary."""
        models = [ModelConfig.from_dict(m) for m in data.get("models", [])]
        return cls(
            generator=data["generator"],
            generator_params=data["generator_params"],
            generate_params=data["generate_params"],
            seed=data["seed"],
            models=models,
            description=data.get("description"),
            tags=data.get("tags", [])
        )
    
    def _canonical_json(self) -> str:
        """
        Generate canonical JSON representation for hashing.
        
        Excludes metadata (description, tags) so that the hash
        only depends on parameters that affect the output.
        """
        # Only include reproducibility-critical fields
        canonical_data = self.to_dict(include_metadata=False)
        
        # Sort keys and use consistent formatting
        return json.dumps(
            canonical_data,
            sort_keys=True,
            separators=(",", ":"),  # Compact, no spaces
            ensure_ascii=True
        )
    
    def content_hash(self) -> str:
        """
        Compute SHA256 hash of simulation configuration.
        
        The same parameters will always produce the same hash,
        enabling content-addressable storage and deduplication.
        
        Returns
        -------
        str
            64-character hexadecimal hash string.
        """
        canonical = self._canonical_json()
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    
    def short_hash(self, length: int = 12) -> str:
        """Return truncated hash for display."""
        return self.content_hash()[:length]
    
    def to_json(self, indent: int = 2) -> str:
        """Serialize to JSON string."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)
    
    @classmethod
    def from_json(cls, json_str: str) -> "SimulationConfig":
        """Deserialize from JSON string."""
        return cls.from_dict(json.loads(json_str))
    
    def to_yaml(self) -> str:
        """Serialize to YAML string (requires PyYAML)."""
        try:
            import yaml
            return yaml.dump(self.to_dict(), default_flow_style=False, sort_keys=True)
        except ImportError:
            raise ImportError("PyYAML required for YAML export. Run: pip install pyyaml")
    
    @classmethod
    def from_yaml(cls, yaml_str: str) -> "SimulationConfig":
        """Deserialize from YAML string."""
        try:
            import yaml
            return cls.from_dict(yaml.safe_load(yaml_str))
        except ImportError:
            raise ImportError("PyYAML required for YAML import. Run: pip install pyyaml")
    
    def save(self, path: Union[str, Path], format: str = "auto") -> None:
        """
        Save configuration to file.
        
        Parameters
        ----------
        path : str or Path
            Output file path.
        format : str
            "json", "yaml", or "auto" (infer from extension).
        """
        path = Path(path)
        
        if format == "auto":
            if path.suffix in (".yaml", ".yml"):
                format = "yaml"
            else:
                format = "json"
        
        if format == "yaml":
            content = self.to_yaml()
        else:
            content = self.to_json()
        
        path.write_text(content)
    
    @classmethod
    def load(cls, path: Union[str, Path]) -> "SimulationConfig":
        """
        Load configuration from file.
        
        Parameters
        ----------
        path : str or Path
            Input file path (.json or .yaml).
        """
        path = Path(path)
        content = path.read_text()
        
        if path.suffix in (".yaml", ".yml"):
            return cls.from_yaml(content)
        else:
            return cls.from_json(content)


@dataclass
class DatasetInfo:
    """
    Metadata about a registered dataset.
    
    Combines configuration, provenance, and storage information.
    """
    hash_id: str
    config: SimulationConfig
    provenance: Provenance
    created_at: str
    size_bytes: int
    storage_path: Optional[str] = None
    aliases: List[str] = field(default_factory=list)  # e.g., ["my_dataset/v1.0"]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "hash_id": self.hash_id,
            "config": self.config.to_dict(),
            "provenance": self.provenance.to_dict(),
            "created_at": self.created_at,
            "size_bytes": self.size_bytes,
            "storage_path": self.storage_path,
            "aliases": self.aliases
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DatasetInfo":
        return cls(
            hash_id=data["hash_id"],
            config=SimulationConfig.from_dict(data["config"]),
            provenance=Provenance.from_dict(data["provenance"]),
            created_at=data["created_at"],
            size_bytes=data["size_bytes"],
            storage_path=data.get("storage_path"),
            aliases=data.get("aliases", [])
        )
    
    @property
    def short_hash(self) -> str:
        """Return truncated hash for display."""
        return self.hash_id[:12]
    
    @property
    def size_human(self) -> str:
        """Human-readable size string."""
        size = self.size_bytes
        for unit in ["B", "KB", "MB", "GB", "TB"]:
            if size < 1024:
                return f"{size:.1f} {unit}"
            size /= 1024
        return f"{size:.1f} PB"

