"""
Tests for BioForge registry module.

Tests for dataset reproducibility, tracking, and storage.
"""

import json
import numpy as np
import pytest
from pathlib import Path
from datetime import datetime, timezone

from bioforge.registry.config import (
    Provenance,
    ModelConfig,
    SimulationConfig,
    DatasetInfo,
)
from bioforge.registry.storage import LocalStorage, StorageStats
from bioforge.registry.registry import DatasetRegistry


class TestProvenance:
    """Tests for Provenance class."""
    
    def test_capture(self):
        """Should capture current environment."""
        prov = Provenance.capture()
        
        assert prov.bioforge_version is not None
        assert prov.numpy_version is not None
        assert prov.python_version is not None
        assert prov.platform_info is not None
        assert prov.timestamp is not None
    
    def test_to_dict(self):
        """Should convert to dictionary."""
        prov = Provenance.capture()
        d = prov.to_dict()
        
        assert isinstance(d, dict)
        assert "bioforge_version" in d
        assert "numpy_version" in d
        assert "python_version" in d
    
    def test_from_dict(self):
        """Should create from dictionary."""
        original = Provenance.capture()
        d = original.to_dict()
        restored = Provenance.from_dict(d)
        
        assert restored.bioforge_version == original.bioforge_version
        assert restored.numpy_version == original.numpy_version
    
    def test_to_json(self):
        """Should serialize to JSON."""
        prov = Provenance.capture()
        json_str = prov.to_json()
        
        assert isinstance(json_str, str)
        data = json.loads(json_str)
        assert "bioforge_version" in data
    
    def test_from_json(self):
        """Should deserialize from JSON."""
        original = Provenance.capture()
        json_str = original.to_json()
        restored = Provenance.from_json(json_str)
        
        assert restored.bioforge_version == original.bioforge_version
    
    def test_timestamp_format(self):
        """Timestamp should be ISO 8601 format."""
        prov = Provenance.capture()
        
        # Should be parseable
        dt = datetime.fromisoformat(prov.timestamp.replace("Z", "+00:00"))
        assert dt is not None


class TestModelConfig:
    """Tests for ModelConfig class."""
    
    def test_create(self):
        """Should create model config."""
        config = ModelConfig(
            model_type="JC69",
            module="bioforge.models.evolution",
            parameters={"seed": 42}
        )
        
        assert config.model_type == "JC69"
        assert config.module == "bioforge.models.evolution"
        assert config.parameters == {"seed": 42}
    
    def test_to_dict(self):
        """Should convert to dictionary."""
        config = ModelConfig(
            model_type="GammaRates",
            module="bioforge.models.rates",
            parameters={"alpha": 0.5, "n_categories": 4}
        )
        d = config.to_dict()
        
        assert d["model_type"] == "GammaRates"
        assert d["parameters"]["alpha"] == 0.5
    
    def test_from_dict(self):
        """Should create from dictionary."""
        d = {
            "model_type": "IndelModel",
            "module": "bioforge.models.indels",
            "parameters": {"insertion_rate": 0.01}
        }
        config = ModelConfig.from_dict(d)
        
        assert config.model_type == "IndelModel"
        assert config.parameters["insertion_rate"] == 0.01


class TestSimulationConfig:
    """Tests for SimulationConfig class."""
    
    def test_create(self):
        """Should create simulation config."""
        config = SimulationConfig(
            generator="DNAGenerator",
            generator_params={"gc_content": 0.5},
            generate_params={"n": 100, "length": 50},
            seed=42
        )
        
        assert config.generator == "DNAGenerator"
        assert config.seed == 42
    
    def test_to_dict(self):
        """Should convert to dictionary."""
        config = SimulationConfig(
            generator="DNAGenerator",
            generator_params={"gc_content": 0.5},
            generate_params={"n": 100, "length": 50},
            seed=42
        )
        d = config.to_dict()
        
        assert d["generator"] == "DNAGenerator"
        assert d["seed"] == 42
    
    def test_from_dict(self):
        """Should create from dictionary."""
        d = {
            "generator": "ProteinGenerator",
            "generator_params": {},
            "generate_params": {"n": 50, "length": 100},
            "seed": 123,
            "models": []
        }
        config = SimulationConfig.from_dict(d)
        
        assert config.generator == "ProteinGenerator"
        assert config.seed == 123
    
    def test_to_json(self):
        """Should serialize to JSON."""
        config = SimulationConfig(
            generator="DNAGenerator",
            generator_params={"gc_content": 0.5},
            generate_params={"n": 100, "length": 50},
            seed=42
        )
        json_str = config.to_json()
        
        assert isinstance(json_str, str)
        data = json.loads(json_str)
        assert data["generator"] == "DNAGenerator"
    
    def test_content_hash(self):
        """Should produce deterministic content hash."""
        config1 = SimulationConfig(
            generator="DNAGenerator",
            generator_params={"gc_content": 0.5},
            generate_params={"n": 100, "length": 50},
            seed=42
        )
        config2 = SimulationConfig(
            generator="DNAGenerator",
            generator_params={"gc_content": 0.5},
            generate_params={"n": 100, "length": 50},
            seed=42
        )
        
        # Same config should produce same hash
        assert config1.content_hash() == config2.content_hash()
    
    def test_content_hash_different(self):
        """Different configs should produce different hashes."""
        config1 = SimulationConfig(
            generator="DNAGenerator",
            generator_params={"gc_content": 0.5},
            generate_params={"n": 100, "length": 50},
            seed=42
        )
        config2 = SimulationConfig(
            generator="DNAGenerator",
            generator_params={"gc_content": 0.6},  # Different!
            generate_params={"n": 100, "length": 50},
            seed=42
        )
        
        assert config1.content_hash() != config2.content_hash()
    
    def test_with_models(self):
        """Should handle model configs."""
        model = ModelConfig(
            model_type="JC69",
            module="bioforge.models.evolution",
            parameters={"seed": 42}
        )
        config = SimulationConfig(
            generator="DNAGenerator",
            generator_params={"gc_content": 0.5},
            generate_params={"n": 100, "length": 50},
            seed=42,
            models=[model]
        )
        
        assert len(config.models) == 1
        assert config.models[0].model_type == "JC69"


class TestStorageStats:
    """Tests for StorageStats class."""
    
    def test_total_human_bytes(self):
        """Should format bytes correctly."""
        stats = StorageStats(
            total_bytes=512,
            n_datasets=1,
            oldest_access=None,
            newest_access=None
        )
        assert "B" in stats.total_human
    
    def test_total_human_kb(self):
        """Should format KB correctly."""
        stats = StorageStats(
            total_bytes=2048,
            n_datasets=1,
            oldest_access=None,
            newest_access=None
        )
        assert "KB" in stats.total_human
    
    def test_total_human_mb(self):
        """Should format MB correctly."""
        stats = StorageStats(
            total_bytes=5 * 1024 * 1024,
            n_datasets=5,
            oldest_access=None,
            newest_access=None
        )
        assert "MB" in stats.total_human
    
    def test_total_human_gb(self):
        """Should format GB correctly."""
        stats = StorageStats(
            total_bytes=2 * 1024 * 1024 * 1024,
            n_datasets=100,
            oldest_access=None,
            newest_access=None
        )
        assert "GB" in stats.total_human


class TestLocalStorage:
    """Tests for LocalStorage class."""
    
    @pytest.fixture
    def storage(self, tmp_path):
        """Create storage in temp directory."""
        return LocalStorage(tmp_path / "cache")
    
    def test_init_creates_directory(self, tmp_path):
        """Should create cache directory."""
        cache_dir = tmp_path / "test_cache"
        storage = LocalStorage(cache_dir)
        
        assert cache_dir.exists()
    
    def test_store_array(self, storage):
        """Should store numpy array."""
        data = np.random.randint(0, 4, size=(100, 50), dtype=np.uint8)
        hash_id = "abc123def456"
        
        path = storage.store(data, hash_id)
        
        assert path.exists()
        assert hash_id in str(path)
    
    def test_store_dict(self, storage):
        """Should store dict of arrays."""
        data = {
            "sequences": np.random.randint(0, 4, size=(100, 50), dtype=np.uint8),
            "labels": np.random.randint(0, 2, size=100),
        }
        hash_id = "def456abc123"
        
        path = storage.store(data, hash_id)
        
        assert path.exists()
    
    def test_store_with_metadata(self, storage):
        """Should store with metadata."""
        data = np.random.randint(0, 4, size=(50, 30), dtype=np.uint8)
        metadata = {"description": "test", "version": "1.0"}
        hash_id = "meta123"
        
        path = storage.store(data, hash_id, metadata=metadata)
        
        assert path.exists()
    
    def test_load_array(self, storage):
        """Should load stored array."""
        original = np.random.randint(0, 4, size=(100, 50), dtype=np.uint8)
        hash_id = "load123"
        
        storage.store(original, hash_id)
        loaded = storage.load(hash_id)
        
        assert np.array_equal(loaded, original)
    
    def test_load_dict(self, storage):
        """Should load stored dict."""
        original = {
            "sequences": np.random.randint(0, 4, size=(100, 50), dtype=np.uint8),
            "labels": np.arange(100),
        }
        hash_id = "loaddict123"
        
        storage.store(original, hash_id)
        loaded = storage.load(hash_id)
        
        assert np.array_equal(loaded["sequences"], original["sequences"])
        assert np.array_equal(loaded["labels"], original["labels"])
    
    def test_exists(self, storage):
        """Should check if hash exists."""
        hash_id = "exists123"
        
        assert not storage.exists(hash_id)
        
        storage.store(np.array([1, 2, 3]), hash_id)
        
        assert storage.exists(hash_id)
    
    def test_delete(self, storage):
        """Should delete stored data."""
        data = np.array([1, 2, 3])
        hash_id = "delete123"
        
        storage.store(data, hash_id)
        assert storage.exists(hash_id)
        
        storage.delete(hash_id)
        assert not storage.exists(hash_id)
    
    def test_cache_size(self, storage):
        """Should calculate total cache size."""
        for i in range(5):
            data = np.random.randint(0, 4, size=(100, 100), dtype=np.uint8)
            storage.store(data, f"size{i}")
        
        size = storage.cache_size()
        
        assert size > 0
    
    def test_get_size(self, storage):
        """Should get size of individual dataset."""
        data = np.random.randint(0, 4, size=(100, 100), dtype=np.uint8)
        hash_id = "getsize123"
        
        storage.store(data, hash_id)
        size = storage.get_size(hash_id)
        
        assert size > 0
    
    def test_get_path(self, storage):
        """Should get path to stored dataset."""
        data = np.array([1, 2, 3])
        hash_id = "getpath123"
        
        storage.store(data, hash_id)
        path = storage.get_path(hash_id)
        
        assert path is not None
        assert path.exists()
    
    def test_get_path_nonexistent(self, storage):
        """Should return None for nonexistent hash."""
        path = storage.get_path("nonexistent")
        
        assert path is None
    
    def test_load_metadata(self, storage):
        """Should load metadata separately."""
        data = np.array([1, 2, 3])
        metadata = {"key": "value", "number": 42}
        hash_id = "loadmeta123"
        
        storage.store(data, hash_id, metadata=metadata)
        loaded_meta = storage.load_metadata(hash_id)
        
        assert loaded_meta == metadata


class TestDatasetRegistry:
    """Tests for DatasetRegistry class."""
    
    @pytest.fixture
    def registry(self, tmp_path):
        """Create registry in temp directory."""
        db_path = tmp_path / "test_registry.db"
        return DatasetRegistry(db_path)
    
    @pytest.fixture
    def sample_config(self):
        """Create sample simulation config."""
        return SimulationConfig(
            generator="DNAGenerator",
            generator_params={"gc_content": 0.5, "seed": 42},
            generate_params={"n": 100, "length": 50},
            seed=42
        )
    
    @pytest.fixture
    def sample_provenance(self):
        """Create sample provenance."""
        return Provenance.capture()
    
    def test_init_creates_database(self, tmp_path):
        """Should create SQLite database."""
        db_path = tmp_path / "new_registry.db"
        registry = DatasetRegistry(db_path)
        
        assert db_path.exists()
    
    def test_register_dataset(self, registry, sample_config, sample_provenance):
        """Should register a new dataset."""
        hash_id = registry.register(
            config=sample_config,
            provenance=sample_provenance,
            size_bytes=1024
        )
        
        assert hash_id is not None
        assert len(hash_id) == 64  # SHA256 hex
    
    def test_get_by_hash(self, registry, sample_config, sample_provenance):
        """Should retrieve dataset by hash."""
        hash_id = registry.register(
            config=sample_config,
            provenance=sample_provenance,
            size_bytes=1024
        )
        
        info = registry.get(hash_id)
        
        assert info is not None
        assert info.hash_id == hash_id
        assert info.config.generator == "DNAGenerator"
    
    def test_alias(self, registry, sample_config, sample_provenance):
        """Should create named alias."""
        hash_id = registry.register(
            config=sample_config,
            provenance=sample_provenance,
            size_bytes=1024
        )
        
        registry.alias(hash_id, name="my_dataset", version="1.0")
        
        # Should be retrievable by alias
        info = registry.get("my_dataset/1.0")
        
        assert info is not None
        assert info.hash_id == hash_id
    
    def test_list(self, registry, sample_provenance):
        """Should list all datasets."""
        # Register multiple datasets
        for i in range(3):
            config = SimulationConfig(
                generator="DNAGenerator",
                generator_params={"gc_content": 0.5, "seed": i},
                generate_params={"n": 100, "length": 50},
                seed=i
            )
            registry.register(config=config, provenance=sample_provenance, size_bytes=1024)
        
        datasets = registry.list()
        
        assert len(datasets) == 3
    
    def test_list_names(self, registry, sample_config, sample_provenance):
        """Should list all alias names."""
        hash_id = registry.register(
            config=sample_config,
            provenance=sample_provenance,
            size_bytes=1024
        )
        
        registry.alias(hash_id, "dataset_a", "1.0")
        registry.alias(hash_id, "dataset_a", "2.0")
        registry.alias(hash_id, "dataset_b", "1.0")
        
        names = registry.list_names()
        
        assert "dataset_a" in names
        assert "dataset_b" in names
    
    def test_add_tag(self, registry, sample_config, sample_provenance):
        """Should add tags to dataset."""
        hash_id = registry.register(
            config=sample_config,
            provenance=sample_provenance,
            size_bytes=1024
        )
        
        registry.add_tag(hash_id, "training")
        registry.add_tag(hash_id, "dna")
        
        tags = registry.list_tags()
        
        # Tags should be in the list
        assert "training" in tags
        assert "dna" in tags
    
    def test_list_by_tag(self, registry, sample_provenance):
        """Should filter datasets by tag."""
        # Register datasets with different tags
        for i in range(3):
            config = SimulationConfig(
                generator="DNAGenerator",
                generator_params={"gc_content": 0.5, "seed": i},
                generate_params={"n": 100, "length": 50},
                seed=i
            )
            hash_id = registry.register(
                config=config, 
                provenance=sample_provenance, 
                size_bytes=1024
            )
            if i < 2:
                registry.add_tag(hash_id, "experiment_a")
            else:
                registry.add_tag(hash_id, "experiment_b")
        
        found = registry.list(tag="experiment_a")
        
        assert len(found) == 2
    
    def test_delete_dataset(self, registry, sample_config, sample_provenance):
        """Should delete dataset."""
        hash_id = registry.register(
            config=sample_config,
            provenance=sample_provenance,
            size_bytes=1024
        )
        
        assert registry.get(hash_id) is not None
        
        registry.delete(hash_id)
        
        assert registry.get(hash_id) is None
    
    def test_get_nonexistent(self, registry):
        """Should return None for nonexistent dataset."""
        info = registry.get("nonexistent_hash")
        
        assert info is None
    
    def test_duplicate_registration(self, registry, sample_config, sample_provenance):
        """Should handle duplicate registration gracefully."""
        hash_id1 = registry.register(
            config=sample_config,
            provenance=sample_provenance,
            size_bytes=1024
        )
        
        # Same config should produce same hash
        hash_id2 = registry.register(
            config=sample_config,
            provenance=sample_provenance,
            size_bytes=1024
        )
        
        assert hash_id1 == hash_id2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
