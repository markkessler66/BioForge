"""
Local storage manager for dataset caching.

Implements content-addressable storage using SHA256 hashes,
with LRU-based cache eviction when size limits are reached.
"""

import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Dict, Any, Union, List
import numpy as np


@dataclass
class StorageStats:
    """Statistics about local storage."""
    total_bytes: int
    n_datasets: int
    oldest_access: Optional[float]  # Unix timestamp
    newest_access: Optional[float]
    
    @property
    def total_human(self) -> str:
        """Human-readable total size."""
        size = self.total_bytes
        for unit in ["B", "KB", "MB", "GB", "TB"]:
            if size < 1024:
                return f"{size:.1f} {unit}"
            size /= 1024
        return f"{size:.1f} PB"


class LocalStorage:
    """
    Local content-addressable storage for datasets.
    
    Stores datasets in a directory structure organized by hash prefix
    for efficient filesystem performance with many files:
    
        cache_dir/
            ab/
                abc123...npz
                abd456...npz
            cd/
                cde789...npz
    
    Supports LRU-based eviction when cache size limits are reached.
    
    Example
    -------
    >>> storage = LocalStorage("~/.bioforge/cache")
    >>> 
    >>> # Store a dataset
    >>> path = storage.store(sequences, "abc123def456...")
    >>> 
    >>> # Load it back
    >>> data = storage.load("abc123def456...")
    >>> 
    >>> # Check cache size and prune if needed
    >>> if storage.cache_size() > 100 * 1024**3:  # 100 GB
    ...     storage.prune(max_bytes=50 * 1024**3)  # Keep 50 GB
    """
    
    def __init__(
        self,
        cache_dir: Union[str, Path] = "~/.bioforge/cache",
        prefix_length: int = 2
    ):
        """
        Initialize local storage.
        
        Parameters
        ----------
        cache_dir : str or Path
            Root directory for cached datasets.
        prefix_length : int
            Number of hash characters for subdirectory prefix.
        """
        self.cache_dir = Path(cache_dir).expanduser().resolve()
        self.prefix_length = prefix_length
        
        # Create cache directory if needed
        self.cache_dir.mkdir(parents=True, exist_ok=True)
    
    def _hash_path(self, hash_id: str) -> Path:
        """Get the file path for a given hash."""
        prefix = hash_id[:self.prefix_length]
        return self.cache_dir / prefix / f"{hash_id}.npz"
    
    def _ensure_prefix_dir(self, hash_id: str) -> Path:
        """Ensure the prefix subdirectory exists."""
        prefix_dir = self.cache_dir / hash_id[:self.prefix_length]
        prefix_dir.mkdir(exist_ok=True)
        return prefix_dir
    
    def store(
        self,
        data: Union[np.ndarray, Dict[str, np.ndarray]],
        hash_id: str,
        metadata: Optional[Dict[str, Any]] = None,
        compressed: bool = True
    ) -> Path:
        """
        Store a dataset.
        
        Parameters
        ----------
        data : np.ndarray or dict of np.ndarray
            Data to store. Can be a single array or dict of arrays.
        hash_id : str
            Content hash identifier.
        metadata : dict, optional
            Additional metadata to store (must be JSON-serializable).
        compressed : bool
            Use compression (default True).
            
        Returns
        -------
        Path
            Path to the stored file.
        """
        self._ensure_prefix_dir(hash_id)
        path = self._hash_path(hash_id)
        
        # Prepare data for saving
        if isinstance(data, np.ndarray):
            save_data = {"data": data}
        else:
            save_data = data.copy()
        
        # Add metadata if provided
        if metadata:
            import json
            save_data["_metadata"] = np.array([json.dumps(metadata)])
        
        # Save
        if compressed:
            np.savez_compressed(path, **save_data)
        else:
            np.savez(path, **save_data)
        
        # Update access time
        os.utime(path, None)
        
        return path
    
    def load(
        self,
        hash_id: str,
        key: Optional[str] = None
    ) -> Union[np.ndarray, Dict[str, np.ndarray]]:
        """
        Load a dataset.
        
        Parameters
        ----------
        hash_id : str
            Content hash identifier.
        key : str, optional
            Specific array key to load. If None, returns all arrays.
            
        Returns
        -------
        np.ndarray or dict
            The loaded data.
            
        Raises
        ------
        FileNotFoundError
            If dataset not found in cache.
        """
        path = self._hash_path(hash_id)
        
        if not path.exists():
            raise FileNotFoundError(f"Dataset {hash_id[:12]}... not found in cache")
        
        # Update access time for LRU tracking
        os.utime(path, None)
        
        # Load data
        loaded = np.load(path, allow_pickle=True)
        
        if key is not None:
            return loaded[key]
        
        # Return single array or dict
        keys = [k for k in loaded.keys() if not k.startswith("_")]
        if len(keys) == 1 and keys[0] == "data":
            return loaded["data"]
        
        return {k: loaded[k] for k in keys}
    
    def load_metadata(self, hash_id: str) -> Optional[Dict[str, Any]]:
        """Load just the metadata for a dataset."""
        path = self._hash_path(hash_id)
        
        if not path.exists():
            return None
        
        loaded = np.load(path, allow_pickle=True)
        
        if "_metadata" in loaded:
            import json
            return json.loads(str(loaded["_metadata"][0]))
        
        return None
    
    def exists(self, hash_id: str) -> bool:
        """Check if a dataset exists in cache."""
        return self._hash_path(hash_id).exists()
    
    def delete(self, hash_id: str) -> bool:
        """
        Delete a dataset from cache.
        
        Returns True if deleted, False if not found.
        """
        path = self._hash_path(hash_id)
        
        if path.exists():
            path.unlink()
            
            # Clean up empty prefix directory
            prefix_dir = path.parent
            if prefix_dir.exists() and not any(prefix_dir.iterdir()):
                prefix_dir.rmdir()
            
            return True
        
        return False
    
    def get_path(self, hash_id: str) -> Optional[Path]:
        """Get the storage path for a hash, or None if not stored."""
        path = self._hash_path(hash_id)
        return path if path.exists() else None
    
    def get_size(self, hash_id: str) -> int:
        """Get the size in bytes of a stored dataset."""
        path = self._hash_path(hash_id)
        if path.exists():
            return path.stat().st_size
        return 0
    
    def get_access_time(self, hash_id: str) -> Optional[float]:
        """Get the last access time (Unix timestamp) of a dataset."""
        path = self._hash_path(hash_id)
        if path.exists():
            return path.stat().st_atime
        return None
    
    def list_all(self) -> List[str]:
        """List all hash IDs in the cache."""
        hash_ids = []
        
        for prefix_dir in self.cache_dir.iterdir():
            if prefix_dir.is_dir() and len(prefix_dir.name) == self.prefix_length:
                for file in prefix_dir.glob("*.npz"):
                    hash_id = file.stem
                    hash_ids.append(hash_id)
        
        return hash_ids
    
    def cache_size(self) -> int:
        """Total size of all cached datasets in bytes."""
        total = 0
        
        for prefix_dir in self.cache_dir.iterdir():
            if prefix_dir.is_dir():
                for file in prefix_dir.glob("*.npz"):
                    total += file.stat().st_size
        
        return total
    
    def stats(self) -> StorageStats:
        """Get statistics about the cache."""
        total_bytes = 0
        n_datasets = 0
        oldest = None
        newest = None
        
        for prefix_dir in self.cache_dir.iterdir():
            if prefix_dir.is_dir():
                for file in prefix_dir.glob("*.npz"):
                    stat = file.stat()
                    total_bytes += stat.st_size
                    n_datasets += 1
                    
                    atime = stat.st_atime
                    if oldest is None or atime < oldest:
                        oldest = atime
                    if newest is None or atime > newest:
                        newest = atime
        
        return StorageStats(
            total_bytes=total_bytes,
            n_datasets=n_datasets,
            oldest_access=oldest,
            newest_access=newest
        )
    
    def prune(
        self,
        max_bytes: Optional[int] = None,
        max_age_days: Optional[float] = None,
        dry_run: bool = False
    ) -> List[str]:
        """
        Prune cache to meet size or age constraints.
        
        Uses LRU eviction: removes least recently accessed files first.
        
        Parameters
        ----------
        max_bytes : int, optional
            Maximum cache size in bytes. Oldest files removed until under limit.
        max_age_days : float, optional
            Remove files not accessed in this many days.
        dry_run : bool
            If True, return files that would be deleted without deleting.
            
        Returns
        -------
        list of str
            Hash IDs of deleted (or would-be-deleted) datasets.
        """
        deleted = []
        
        # Collect all files with their access times and sizes
        files = []
        for prefix_dir in self.cache_dir.iterdir():
            if prefix_dir.is_dir():
                for file in prefix_dir.glob("*.npz"):
                    stat = file.stat()
                    files.append({
                        "path": file,
                        "hash_id": file.stem,
                        "size": stat.st_size,
                        "atime": stat.st_atime
                    })
        
        # Sort by access time (oldest first)
        files.sort(key=lambda f: f["atime"])
        
        current_time = time.time()
        current_size = sum(f["size"] for f in files)
        
        for file_info in files:
            should_delete = False
            
            # Check age constraint
            if max_age_days is not None:
                age_days = (current_time - file_info["atime"]) / 86400
                if age_days > max_age_days:
                    should_delete = True
            
            # Check size constraint
            if max_bytes is not None and current_size > max_bytes:
                should_delete = True
            
            if should_delete:
                if not dry_run:
                    file_info["path"].unlink()
                    
                    # Clean up empty prefix directory
                    prefix_dir = file_info["path"].parent
                    if not any(prefix_dir.iterdir()):
                        prefix_dir.rmdir()
                
                deleted.append(file_info["hash_id"])
                current_size -= file_info["size"]
        
        return deleted
    
    def clear(self) -> int:
        """
        Clear all cached datasets.
        
        Returns the number of datasets deleted.
        """
        count = 0
        
        for prefix_dir in self.cache_dir.iterdir():
            if prefix_dir.is_dir():
                for file in prefix_dir.glob("*.npz"):
                    file.unlink()
                    count += 1
                
                # Remove empty prefix directory
                if not any(prefix_dir.iterdir()):
                    prefix_dir.rmdir()
        
        return count

