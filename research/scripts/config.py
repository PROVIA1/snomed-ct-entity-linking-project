"""
Configuration loader with strict validation.
No defaults, no fallbacks - errors if any required file is missing.
"""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Optional

import yaml


# Project root (scripts/ -> research/ -> project root)
PROJECT_ROOT = Path(__file__).parent.parent.parent.resolve()

# Config file location
CONFIG_PATH = PROJECT_ROOT / "research" / "config.yaml"


def load_config(config_path: Optional[Path] = None, validate: bool = True) -> dict:
    """
    Load and optionally validate configuration.

    Args:
        config_path: Optional path to config file. Defaults to research/config.yaml
        validate: If True (default), validates all required data files exist.
                  Set to False for utility scripts that only need paths.

    Returns:
        Configuration dictionary

    Raises:
        SystemExit: If config file not found or validation fails
    """
    if config_path is None:
        config_path = CONFIG_PATH

    if not config_path.exists():
        print(f"\nERROR: Config file not found: {config_path}")
        print("Please create research/config.yaml with required data paths.")
        sys.exit(1)

    with open(config_path) as f:
        config = yaml.safe_load(f)

    if validate:
        validate_required_data(config)

    return config


def resolve_path(path_str: str) -> Path:
    """Resolve a path from config relative to PROJECT_ROOT."""
    p = Path(path_str)
    if p.is_absolute():
        return p
    return (PROJECT_ROOT / p).resolve()


def validate_required_data(config: dict) -> None:
    """
    Validate all required data files exist.
    Exits immediately if any required file is missing.

    Required data:
    - SNOMED RF2 directory with Snapshot/Terminology/
    - PhysioNet dataset (train/test notes and annotations)
    - Athena/OMOP vocabulary files
    """
    errors = []

    # 1. SNOMED RF2 directory
    rf2_dir = resolve_path(config["data"]["snomed_rf2_dir"])
    if not rf2_dir.exists():
        errors.append(f"SNOMED RF2 directory not found: {rf2_dir}")
    else:
        # Check for key RF2 subdirectory
        snapshot_term = rf2_dir / "Snapshot" / "Terminology"
        if not snapshot_term.exists():
            errors.append(f"SNOMED Snapshot/Terminology not found in: {rf2_dir}")
        else:
            # Check for required RF2 files
            desc_files = list(snapshot_term.glob("sct2_Description_Snapshot-en_INT_*.txt"))
            rel_files = list(snapshot_term.glob("sct2_Relationship_Snapshot_INT_*.txt"))
            if not desc_files:
                errors.append(f"SNOMED Description file not found in: {snapshot_term}")
            if not rel_files:
                errors.append(f"SNOMED Relationship file not found in: {snapshot_term}")

    # 2. PhysioNet files (ALL required)
    physionet = config["data"]["physionet"]
    for key, path in physionet.items():
        p = resolve_path(path)
        if not p.exists():
            errors.append(f"PhysioNet {key} not found: {p}")

    # 3. Athena files (ALL required)
    athena = config["data"]["athena"]
    for key, path in athena.items():
        p = resolve_path(path)
        if not p.exists():
            errors.append(f"Athena {key} not found: {p}")

    # If any errors, print them all and exit
    if errors:
        print("\n" + "=" * 60)
        print("CONFIGURATION ERROR: Required data files missing")
        print("=" * 60)
        for e in errors:
            print(f"  ✗ {e}")
        print()
        print("Please ensure all data files are downloaded and paths are correct.")
        print("See README.md for data acquisition instructions:")
        print("  - SNOMED CT: https://mlds.ihtsdotools.org")
        print("  - PhysioNet: https://physionet.org/content/snomed-ct-entity-challenge/1.1.0/")
        print("  - Athena:    https://athena.ohdsi.org")
        sys.exit(1)

    print("✓ All required data files validated")


def get_rf2_paths(config: dict) -> dict:
    """
    Get RF2 file paths from config using glob patterns.

    This handles different release dates automatically by matching patterns
    rather than hardcoding specific filenames.

    Args:
        config: Configuration dictionary

    Returns:
        Dictionary with keys: relationship, description, text_definition

    Raises:
        SystemExit: If required RF2 files not found
    """
    rf2_dir = resolve_path(config["data"]["snomed_rf2_dir"])
    term_dir = rf2_dir / "Snapshot" / "Terminology"

    # Find files by pattern (handles different release dates)
    rel_files = list(term_dir.glob("sct2_Relationship_Snapshot_INT_*.txt"))
    desc_files = list(term_dir.glob("sct2_Description_Snapshot-en_INT_*.txt"))
    def_files = list(term_dir.glob("sct2_TextDefinition_Snapshot-en_INT_*.txt"))

    if not rel_files:
        raise FileNotFoundError(f"Relationship file not found in {term_dir}")
    if not desc_files:
        raise FileNotFoundError(f"Description file not found in {term_dir}")

    return {
        "relationship": rel_files[0],
        "description": desc_files[0],
        "text_definition": def_files[0] if def_files else None,
    }


def get_terms_parquet_path(config: dict) -> Path:
    """Get terms.parquet path from config."""
    return resolve_path(config["data"]["terms_parquet"])


def get_physionet_paths(config: dict) -> dict:
    """Get PhysioNet file paths from config."""
    return {
        "train_notes": resolve_path(config["data"]["physionet"]["train_notes"]),
        "train_annotations": resolve_path(config["data"]["physionet"]["train_annotations"]),
        "test_notes": resolve_path(config["data"]["physionet"]["test_notes"]),
        "test_annotations": resolve_path(config["data"]["physionet"]["test_annotations"]),
    }


def get_athena_paths(config: dict) -> dict:
    """Get Athena file paths from config."""
    return {
        "concept_file": resolve_path(config["data"]["athena"]["concept_file"]),
        "relationship_file": resolve_path(config["data"]["athena"]["relationship_file"]),
    }


def get_model_config(config: dict) -> dict:
    """Get model configuration."""
    return {
        "gliner": config["models"]["gliner"],
        "krissbert": config["models"]["krissbert"],
        "gliner_local": config["models"].get("gliner_local"),
    }


def get_infrastructure_config(config: dict) -> dict:
    """Get infrastructure configuration."""
    return {
        "qdrant_url": config["infrastructure"]["qdrant_url"],
        "qdrant_collection": config["infrastructure"]["qdrant_collection"],
    }
