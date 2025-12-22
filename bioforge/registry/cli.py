"""
Command-line interface for bioforge registry.

Usage:
    bioforge registry list [--tag TAG] [--name NAME] [--limit N]
    bioforge registry info <identifier>
    bioforge registry export <identifier> <output_file>
    bioforge registry delete <identifier> [--data]
    bioforge registry tags
    bioforge registry names
    bioforge registry stats
    bioforge registry prune [--max-size SIZE] [--max-age DAYS] [--dry-run]
    bioforge reproduce <config_file> -o <output_file>
"""

import argparse
import sys
from pathlib import Path
from typing import Optional
import json

from .registry import DatasetRegistry
from .config import SimulationConfig


def get_default_registry() -> DatasetRegistry:
    """Get the default registry."""
    return DatasetRegistry()


def cmd_list(args) -> int:
    """List registered datasets."""
    registry = get_default_registry()
    
    datasets = registry.list(
        tag=args.tag,
        name=args.name,
        generator=args.generator,
        limit=args.limit
    )
    
    if not datasets:
        print("No datasets found.")
        return 0
    
    # Print header
    print(f"{'Hash':<14} {'Generator':<16} {'Size':<10} {'Created':<20} {'Aliases'}")
    print("-" * 80)
    
    for ds in datasets:
        aliases = ", ".join(ds.aliases) if ds.aliases else "-"
        created = ds.created_at[:19].replace("T", " ")  # Truncate to seconds
        print(f"{ds.hash_id[:12]:<14} {ds.config.generator:<16} {ds.size_human:<10} {created:<20} {aliases}")
    
    print(f"\nTotal: {len(datasets)} dataset(s)")
    return 0


def cmd_info(args) -> int:
    """Show detailed info about a dataset."""
    registry = get_default_registry()
    
    info = registry.get(args.identifier)
    if info is None:
        print(f"Error: Dataset not found: {args.identifier}", file=sys.stderr)
        return 1
    
    print(f"Dataset: {info.hash_id}")
    print(f"Short Hash: {info.hash_id[:12]}")
    print()
    
    if info.aliases:
        print("Aliases:")
        for alias in info.aliases:
            print(f"  - {alias}")
        print()
    
    print("Configuration:")
    print(f"  Generator: {info.config.generator}")
    print(f"  Seed: {info.config.seed}")
    print(f"  Generator Params: {json.dumps(info.config.generator_params, indent=4)}")
    print(f"  Generate Params: {json.dumps(info.config.generate_params, indent=4)}")
    
    if info.config.models:
        print(f"  Models:")
        for model in info.config.models:
            print(f"    - {model.model_type}: {model.parameters}")
    print()
    
    print("Provenance:")
    print(f"  bioforge: {info.provenance.bioforge_version}")
    print(f"  numpy: {info.provenance.numpy_version}")
    print(f"  python: {info.provenance.python_version}")
    print(f"  platform: {info.provenance.platform_info}")
    print(f"  timestamp: {info.provenance.timestamp}")
    if info.provenance.git_commit:
        dirty = " (dirty)" if info.provenance.git_dirty else ""
        print(f"  git commit: {info.provenance.git_commit}{dirty}")
    print()
    
    print("Storage:")
    print(f"  Size: {info.size_human}")
    print(f"  Path: {info.storage_path or 'Not stored locally'}")
    print(f"  Created: {info.created_at}")
    
    return 0


def cmd_export(args) -> int:
    """Export dataset configuration to file."""
    registry = get_default_registry()
    
    info = registry.get(args.identifier)
    if info is None:
        print(f"Error: Dataset not found: {args.identifier}", file=sys.stderr)
        return 1
    
    output = Path(args.output)
    info.config.save(output)
    
    print(f"Configuration exported to: {output}")
    return 0


def cmd_delete(args) -> int:
    """Delete a dataset from the registry."""
    registry = get_default_registry()
    
    # Confirm
    info = registry.get(args.identifier)
    if info is None:
        print(f"Error: Dataset not found: {args.identifier}", file=sys.stderr)
        return 1
    
    if not args.yes:
        print(f"Delete dataset {info.hash_id[:12]}?")
        if info.aliases:
            print(f"  Aliases: {', '.join(info.aliases)}")
        print(f"  Size: {info.size_human}")
        if args.data:
            print("  WARNING: This will also delete stored data!")
        
        response = input("Confirm [y/N]: ")
        if response.lower() != "y":
            print("Aborted.")
            return 0
    
    registry.delete(info.hash_id, delete_storage=args.data)
    print(f"Deleted: {info.hash_id[:12]}")
    return 0


def cmd_tags(args) -> int:
    """List all tags."""
    registry = get_default_registry()
    
    tags = registry.list_tags()
    if not tags:
        print("No tags found.")
        return 0
    
    print("Tags:")
    for tag in tags:
        print(f"  - {tag}")
    return 0


def cmd_names(args) -> int:
    """List all alias names with versions."""
    registry = get_default_registry()
    
    names = registry.list_names()
    if not names:
        print("No named datasets found.")
        return 0
    
    print("Named Datasets:")
    for name in names:
        versions = registry.list_versions(name)
        print(f"  {name}:")
        for v in versions:
            print(f"    - {v}")
    return 0


def cmd_stats(args) -> int:
    """Show registry statistics."""
    registry = get_default_registry()
    
    count = registry.count()
    total_size = registry.total_size()
    storage_stats = registry.storage.stats()
    
    # Format sizes
    def human_size(size_bytes):
        for unit in ["B", "KB", "MB", "GB", "TB"]:
            if size_bytes < 1024:
                return f"{size_bytes:.1f} {unit}"
            size_bytes /= 1024
        return f"{size_bytes:.1f} PB"
    
    print("Registry Statistics")
    print("-" * 40)
    print(f"Registered datasets: {count}")
    print(f"Total registered size: {human_size(total_size)}")
    print()
    print("Local Cache:")
    print(f"  Cached datasets: {storage_stats.n_datasets}")
    print(f"  Cache size: {storage_stats.total_human}")
    print(f"  Cache location: {registry.storage.cache_dir}")
    
    return 0


def cmd_prune(args) -> int:
    """Prune the local cache."""
    registry = get_default_registry()
    
    max_bytes = None
    if args.max_size:
        # Parse size string (e.g., "10GB", "500MB")
        size_str = args.max_size.upper()
        multipliers = {"B": 1, "KB": 1024, "MB": 1024**2, "GB": 1024**3, "TB": 1024**4}
        for suffix, mult in multipliers.items():
            if size_str.endswith(suffix):
                max_bytes = int(float(size_str[:-len(suffix)]) * mult)
                break
        else:
            max_bytes = int(size_str)
    
    deleted = registry.storage.prune(
        max_bytes=max_bytes,
        max_age_days=args.max_age,
        dry_run=args.dry_run
    )
    
    if args.dry_run:
        print(f"Would delete {len(deleted)} dataset(s):")
    else:
        print(f"Deleted {len(deleted)} dataset(s):")
    
    for hash_id in deleted[:10]:
        print(f"  - {hash_id[:12]}...")
    
    if len(deleted) > 10:
        print(f"  ... and {len(deleted) - 10} more")
    
    return 0


def cmd_reproduce(args) -> int:
    """Reproduce a dataset from config file."""
    import numpy as np
    from . import reproduce
    
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Error: Config file not found: {config_path}", file=sys.stderr)
        return 1
    
    print(f"Loading config from: {config_path}")
    config = SimulationConfig.load(config_path)
    
    print(f"Reproducing dataset...")
    print(f"  Generator: {config.generator}")
    print(f"  Seed: {config.seed}")
    
    data = reproduce(config)
    
    output = Path(args.output)
    if output.suffix == ".npy":
        np.save(output, data)
    else:
        np.savez_compressed(output, data=data)
    
    print(f"Saved to: {output}")
    print(f"Shape: {data.shape}, dtype: {data.dtype}")
    
    return 0


def main(argv: Optional[list] = None) -> int:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        prog="bioforge",
        description="Bioforge dataset registry and reproducibility tools"
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Commands")
    
    # registry subcommand
    registry_parser = subparsers.add_parser("registry", help="Dataset registry operations")
    registry_sub = registry_parser.add_subparsers(dest="subcommand")
    
    # registry list
    list_parser = registry_sub.add_parser("list", help="List datasets")
    list_parser.add_argument("--tag", help="Filter by tag")
    list_parser.add_argument("--name", help="Filter by alias name")
    list_parser.add_argument("--generator", help="Filter by generator type")
    list_parser.add_argument("--limit", type=int, default=50, help="Max results")
    
    # registry info
    info_parser = registry_sub.add_parser("info", help="Show dataset info")
    info_parser.add_argument("identifier", help="Hash or name/version")
    
    # registry export
    export_parser = registry_sub.add_parser("export", help="Export config")
    export_parser.add_argument("identifier", help="Hash or name/version")
    export_parser.add_argument("output", help="Output file (.json or .yaml)")
    
    # registry delete
    delete_parser = registry_sub.add_parser("delete", help="Delete dataset")
    delete_parser.add_argument("identifier", help="Hash or name/version")
    delete_parser.add_argument("--data", action="store_true", help="Also delete stored data")
    delete_parser.add_argument("-y", "--yes", action="store_true", help="Skip confirmation")
    
    # registry tags
    registry_sub.add_parser("tags", help="List all tags")
    
    # registry names
    registry_sub.add_parser("names", help="List named datasets")
    
    # registry stats
    registry_sub.add_parser("stats", help="Show statistics")
    
    # registry prune
    prune_parser = registry_sub.add_parser("prune", help="Prune cache")
    prune_parser.add_argument("--max-size", help="Max cache size (e.g., 10GB)")
    prune_parser.add_argument("--max-age", type=float, help="Max age in days")
    prune_parser.add_argument("--dry-run", action="store_true", help="Show what would be deleted")
    
    # reproduce command
    reproduce_parser = subparsers.add_parser("reproduce", help="Reproduce from config")
    reproduce_parser.add_argument("config", help="Config file (.json or .yaml)")
    reproduce_parser.add_argument("-o", "--output", required=True, help="Output file")
    
    args = parser.parse_args(argv)
    
    if args.command == "registry":
        if args.subcommand == "list":
            return cmd_list(args)
        elif args.subcommand == "info":
            return cmd_info(args)
        elif args.subcommand == "export":
            return cmd_export(args)
        elif args.subcommand == "delete":
            return cmd_delete(args)
        elif args.subcommand == "tags":
            return cmd_tags(args)
        elif args.subcommand == "names":
            return cmd_names(args)
        elif args.subcommand == "stats":
            return cmd_stats(args)
        elif args.subcommand == "prune":
            return cmd_prune(args)
        else:
            registry_parser.print_help()
            return 0
    elif args.command == "reproduce":
        return cmd_reproduce(args)
    else:
        parser.print_help()
        return 0


if __name__ == "__main__":
    sys.exit(main())

