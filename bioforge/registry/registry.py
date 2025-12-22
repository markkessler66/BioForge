"""
Dataset registry with SQLite backend.

Provides persistent tracking of generated datasets with full
configuration and provenance metadata.
"""

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, List, Dict, Any, Union, Iterator

from .config import SimulationConfig, Provenance, DatasetInfo
from .storage import LocalStorage


class DatasetRegistry:
    """
    SQLite-backed registry for tracking simulated datasets.
    
    Maintains a database of all generated datasets with:
    - Content-addressable hash IDs
    - Full simulation configuration
    - Provenance (versions, timestamps, environment)
    - Named aliases with versioning
    
    Example
    -------
    >>> registry = DatasetRegistry()
    >>> 
    >>> # Register a new dataset
    >>> hash_id = registry.register(
    ...     config=simulation_config,
    ...     provenance=Provenance.capture(),
    ...     data_path="/path/to/data.npz",
    ...     size_bytes=1024000
    ... )
    >>> 
    >>> # Create a human-readable alias
    >>> registry.alias(hash_id, "my_experiment", "1.0")
    >>> 
    >>> # Retrieve by alias
    >>> info = registry.get("my_experiment/1.0")
    >>> 
    >>> # Or by hash
    >>> info = registry.get(hash_id)
    """
    
    SCHEMA_VERSION = 1
    
    def __init__(
        self,
        db_path: Union[str, Path] = "~/.bioforge/registry.db",
        storage: Optional[LocalStorage] = None
    ):
        """
        Initialize the registry.
        
        Parameters
        ----------
        db_path : str or Path
            Path to SQLite database file.
        storage : LocalStorage, optional
            Storage backend. Created automatically if not provided.
        """
        self.db_path = Path(db_path).expanduser().resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        
        if storage is None:
            cache_dir = self.db_path.parent / "cache"
            storage = LocalStorage(cache_dir)
        self.storage = storage
        
        # Initialize database
        self._init_db()
    
    def _init_db(self):
        """Initialize database schema."""
        with self._connect() as conn:
            conn.executescript("""
                -- Main datasets table
                CREATE TABLE IF NOT EXISTS datasets (
                    hash_id TEXT PRIMARY KEY,
                    config_json TEXT NOT NULL,
                    provenance_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    storage_path TEXT
                );
                
                -- Named aliases (human-readable identifiers)
                CREATE TABLE IF NOT EXISTS aliases (
                    name TEXT NOT NULL,
                    version TEXT NOT NULL,
                    hash_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (name, version),
                    FOREIGN KEY (hash_id) REFERENCES datasets(hash_id)
                );
                
                -- Tags for categorization
                CREATE TABLE IF NOT EXISTS tags (
                    hash_id TEXT NOT NULL,
                    tag TEXT NOT NULL,
                    PRIMARY KEY (hash_id, tag),
                    FOREIGN KEY (hash_id) REFERENCES datasets(hash_id)
                );
                
                -- Schema version tracking
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT
                );
                
                -- Indexes for common queries
                CREATE INDEX IF NOT EXISTS idx_datasets_created 
                    ON datasets(created_at);
                CREATE INDEX IF NOT EXISTS idx_aliases_hash 
                    ON aliases(hash_id);
                CREATE INDEX IF NOT EXISTS idx_tags_tag 
                    ON tags(tag);
            """)
            
            # Store schema version
            conn.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
                ("schema_version", str(self.SCHEMA_VERSION))
            )
    
    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Context manager for database connections."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
    
    def register(
        self,
        config: SimulationConfig,
        provenance: Provenance,
        size_bytes: int,
        storage_path: Optional[str] = None,
        name: Optional[str] = None,
        version: Optional[str] = None,
        tags: Optional[List[str]] = None
    ) -> str:
        """
        Register a new dataset.
        
        Parameters
        ----------
        config : SimulationConfig
            Simulation configuration.
        provenance : Provenance
            Environment and version info.
        size_bytes : int
            Size of the dataset in bytes.
        storage_path : str, optional
            Path to stored data file.
        name : str, optional
            Human-readable name for alias.
        version : str, optional
            Version string for alias (required if name provided).
        tags : list of str, optional
            Tags for categorization.
            
        Returns
        -------
        str
            Content hash ID of the registered dataset.
        """
        hash_id = config.content_hash()
        created_at = datetime.now(timezone.utc).isoformat()
        
        with self._connect() as conn:
            # Check if already exists
            existing = conn.execute(
                "SELECT hash_id FROM datasets WHERE hash_id = ?",
                (hash_id,)
            ).fetchone()
            
            if existing:
                # Update storage path if provided
                if storage_path:
                    conn.execute(
                        "UPDATE datasets SET storage_path = ? WHERE hash_id = ?",
                        (storage_path, hash_id)
                    )
            else:
                # Insert new dataset
                conn.execute(
                    """INSERT INTO datasets 
                       (hash_id, config_json, provenance_json, created_at, size_bytes, storage_path)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (
                        hash_id,
                        config.to_json(),
                        provenance.to_json(),
                        created_at,
                        size_bytes,
                        storage_path
                    )
                )
            
            # Add alias if provided
            if name and version:
                self._add_alias(conn, hash_id, name, version)
            
            # Add tags
            if tags:
                for tag in tags:
                    conn.execute(
                        "INSERT OR IGNORE INTO tags (hash_id, tag) VALUES (?, ?)",
                        (hash_id, tag)
                    )
        
        return hash_id
    
    def _add_alias(
        self,
        conn: sqlite3.Connection,
        hash_id: str,
        name: str,
        version: str
    ):
        """Add an alias (within an existing transaction)."""
        created_at = datetime.now(timezone.utc).isoformat()
        
        # Check if alias exists
        existing = conn.execute(
            "SELECT hash_id FROM aliases WHERE name = ? AND version = ?",
            (name, version)
        ).fetchone()
        
        if existing:
            if existing["hash_id"] != hash_id:
                raise ValueError(
                    f"Alias {name}/{version} already exists for different dataset"
                )
        else:
            conn.execute(
                "INSERT INTO aliases (name, version, hash_id, created_at) VALUES (?, ?, ?, ?)",
                (name, version, hash_id, created_at)
            )
    
    def alias(self, hash_id: str, name: str, version: str):
        """
        Create a named alias for a dataset.
        
        Parameters
        ----------
        hash_id : str
            Content hash of the dataset.
        name : str
            Human-readable name (e.g., "protein_benchmark").
        version : str
            Version string (e.g., "1.0", "2.0-beta").
        """
        with self._connect() as conn:
            # Verify dataset exists
            exists = conn.execute(
                "SELECT 1 FROM datasets WHERE hash_id = ?",
                (hash_id,)
            ).fetchone()
            
            if not exists:
                raise KeyError(f"Dataset {hash_id[:12]}... not found")
            
            self._add_alias(conn, hash_id, name, version)
    
    def get(self, identifier: str) -> Optional[DatasetInfo]:
        """
        Retrieve dataset info by hash or alias.
        
        Parameters
        ----------
        identifier : str
            Either a content hash or "name/version" alias.
            
        Returns
        -------
        DatasetInfo or None
            Dataset information, or None if not found.
        """
        with self._connect() as conn:
            # Check if it's an alias (contains /)
            if "/" in identifier:
                parts = identifier.split("/", 1)
                name, version = parts[0], parts[1]
                
                row = conn.execute(
                    """SELECT d.*, a.name as alias_name, a.version as alias_version
                       FROM datasets d
                       JOIN aliases a ON d.hash_id = a.hash_id
                       WHERE a.name = ? AND a.version = ?""",
                    (name, version)
                ).fetchone()
            else:
                # It's a hash (or prefix)
                if len(identifier) < 64:
                    # Prefix match
                    row = conn.execute(
                        "SELECT * FROM datasets WHERE hash_id LIKE ?",
                        (identifier + "%",)
                    ).fetchone()
                else:
                    row = conn.execute(
                        "SELECT * FROM datasets WHERE hash_id = ?",
                        (identifier,)
                    ).fetchone()
            
            if not row:
                return None
            
            # Get all aliases for this dataset
            aliases = conn.execute(
                "SELECT name, version FROM aliases WHERE hash_id = ?",
                (row["hash_id"],)
            ).fetchall()
            
            alias_strs = [f"{a['name']}/{a['version']}" for a in aliases]
            
            return DatasetInfo(
                hash_id=row["hash_id"],
                config=SimulationConfig.from_json(row["config_json"]),
                provenance=Provenance.from_json(row["provenance_json"]),
                created_at=row["created_at"],
                size_bytes=row["size_bytes"],
                storage_path=row["storage_path"],
                aliases=alias_strs
            )
    
    def exists(self, config_or_hash: Union[SimulationConfig, str]) -> bool:
        """
        Check if a dataset exists in the registry.
        
        Parameters
        ----------
        config_or_hash : SimulationConfig or str
            Configuration to check, or hash ID.
        """
        if isinstance(config_or_hash, SimulationConfig):
            hash_id = config_or_hash.content_hash()
        else:
            hash_id = config_or_hash
        
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM datasets WHERE hash_id = ?",
                (hash_id,)
            ).fetchone()
            return row is not None
    
    def list(
        self,
        tag: Optional[str] = None,
        name: Optional[str] = None,
        generator: Optional[str] = None,
        limit: int = 100,
        offset: int = 0
    ) -> List[DatasetInfo]:
        """
        List datasets with optional filtering.
        
        Parameters
        ----------
        tag : str, optional
            Filter by tag.
        name : str, optional
            Filter by alias name (any version).
        generator : str, optional
            Filter by generator type.
        limit : int
            Maximum results to return.
        offset : int
            Number of results to skip.
            
        Returns
        -------
        list of DatasetInfo
            Matching datasets, newest first.
        """
        with self._connect() as conn:
            query = "SELECT DISTINCT d.* FROM datasets d"
            params = []
            joins = []
            conditions = []
            
            if tag:
                joins.append("JOIN tags t ON d.hash_id = t.hash_id")
                conditions.append("t.tag = ?")
                params.append(tag)
            
            if name:
                joins.append("JOIN aliases a ON d.hash_id = a.hash_id")
                conditions.append("a.name = ?")
                params.append(name)
            
            if generator:
                conditions.append("json_extract(d.config_json, '$.generator') = ?")
                params.append(generator)
            
            if joins:
                query += " " + " ".join(joins)
            
            if conditions:
                query += " WHERE " + " AND ".join(conditions)
            
            query += " ORDER BY d.created_at DESC LIMIT ? OFFSET ?"
            params.extend([limit, offset])
            
            rows = conn.execute(query, params).fetchall()
            
            results = []
            for row in rows:
                # Get aliases
                aliases = conn.execute(
                    "SELECT name, version FROM aliases WHERE hash_id = ?",
                    (row["hash_id"],)
                ).fetchall()
                alias_strs = [f"{a['name']}/{a['version']}" for a in aliases]
                
                results.append(DatasetInfo(
                    hash_id=row["hash_id"],
                    config=SimulationConfig.from_json(row["config_json"]),
                    provenance=Provenance.from_json(row["provenance_json"]),
                    created_at=row["created_at"],
                    size_bytes=row["size_bytes"],
                    storage_path=row["storage_path"],
                    aliases=alias_strs
                ))
            
            return results
    
    def delete(self, hash_id: str, delete_storage: bool = False) -> bool:
        """
        Delete a dataset from the registry.
        
        Parameters
        ----------
        hash_id : str
            Content hash of dataset to delete.
        delete_storage : bool
            Also delete the stored data file.
            
        Returns
        -------
        bool
            True if deleted, False if not found.
        """
        with self._connect() as conn:
            row = conn.execute(
                "SELECT storage_path FROM datasets WHERE hash_id = ?",
                (hash_id,)
            ).fetchone()
            
            if not row:
                return False
            
            # Delete from all tables
            conn.execute("DELETE FROM tags WHERE hash_id = ?", (hash_id,))
            conn.execute("DELETE FROM aliases WHERE hash_id = ?", (hash_id,))
            conn.execute("DELETE FROM datasets WHERE hash_id = ?", (hash_id,))
            
            # Optionally delete storage
            if delete_storage:
                self.storage.delete(hash_id)
            
            return True
    
    def add_tag(self, hash_id: str, tag: str):
        """Add a tag to a dataset."""
        with self._connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO tags (hash_id, tag) VALUES (?, ?)",
                (hash_id, tag)
            )
    
    def remove_tag(self, hash_id: str, tag: str):
        """Remove a tag from a dataset."""
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM tags WHERE hash_id = ? AND tag = ?",
                (hash_id, tag)
            )
    
    def get_tags(self, hash_id: str) -> List[str]:
        """Get all tags for a dataset."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT tag FROM tags WHERE hash_id = ?",
                (hash_id,)
            ).fetchall()
            return [r["tag"] for r in rows]
    
    def list_tags(self) -> List[str]:
        """List all unique tags in the registry."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT tag FROM tags ORDER BY tag"
            ).fetchall()
            return [r["tag"] for r in rows]
    
    def list_names(self) -> List[str]:
        """List all unique alias names in the registry."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT name FROM aliases ORDER BY name"
            ).fetchall()
            return [r["name"] for r in rows]
    
    def list_versions(self, name: str) -> List[str]:
        """List all versions for a given alias name."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT version FROM aliases WHERE name = ? ORDER BY created_at DESC",
                (name,)
            ).fetchall()
            return [r["version"] for r in rows]
    
    def count(self) -> int:
        """Count total datasets in registry."""
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) as n FROM datasets").fetchone()
            return row["n"]
    
    def total_size(self) -> int:
        """Total size of all registered datasets in bytes."""
        with self._connect() as conn:
            row = conn.execute("SELECT SUM(size_bytes) as total FROM datasets").fetchone()
            return row["total"] or 0
    
    def search(self, query: str) -> List[DatasetInfo]:
        """
        Search datasets by description, tags, or alias names.
        
        Simple text search across metadata.
        """
        with self._connect() as conn:
            pattern = f"%{query}%"
            
            rows = conn.execute(
                """SELECT DISTINCT d.* FROM datasets d
                   LEFT JOIN aliases a ON d.hash_id = a.hash_id
                   LEFT JOIN tags t ON d.hash_id = t.hash_id
                   WHERE d.config_json LIKE ?
                      OR a.name LIKE ?
                      OR t.tag LIKE ?
                   ORDER BY d.created_at DESC
                   LIMIT 50""",
                (pattern, pattern, pattern)
            ).fetchall()
            
            results = []
            for row in rows:
                aliases = conn.execute(
                    "SELECT name, version FROM aliases WHERE hash_id = ?",
                    (row["hash_id"],)
                ).fetchall()
                alias_strs = [f"{a['name']}/{a['version']}" for a in aliases]
                
                results.append(DatasetInfo(
                    hash_id=row["hash_id"],
                    config=SimulationConfig.from_json(row["config_json"]),
                    provenance=Provenance.from_json(row["provenance_json"]),
                    created_at=row["created_at"],
                    size_bytes=row["size_bytes"],
                    storage_path=row["storage_path"],
                    aliases=alias_strs
                ))
            
            return results

