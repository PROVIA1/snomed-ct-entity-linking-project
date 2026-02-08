"""
Configuration management for SNOMED-CT Entity Linking.

Simple config loading:
- If path provided: load it (error if not found)
- If no path: use package default

Environment variables can override any setting.
"""

import importlib.resources
import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class QdrantConfig(BaseModel):
    """Qdrant vector database configuration."""

    url: str = Field(default="http://localhost:6333")
    api_key: str | None = Field(default=None)
    collection: str = Field(default="snomed_krissbert")
    timeout: int = Field(default=180)


class ModelConfig(BaseModel):
    """Model configuration."""

    krissbert: str = Field(default="microsoft/BiomedNLP-KRISSBERT-PubMed-UMLS-EL")
    gliner_path: str | None = Field(default=None)
    entity_types_path: str | None = Field(default=None)


class SearchConfig(BaseModel):
    """Search and linking configuration."""

    context_window: int = Field(default=10)
    fetch_limit: int = Field(default=5000)
    top_k: int = Field(default=5)
    max_length: int = Field(default=128)


class ProcessingConfig(BaseModel):
    """Processing configuration."""

    batch_size: int = Field(default=256)
    device: str | None = Field(default=None)  # None = auto-detect


class GlinerConfig(BaseModel):
    """GLiNER detector configuration."""

    threshold: float = Field(default=0.5)
    max_chars: int = Field(default=8000)
    overlap: int = Field(default=800)


class PipelineConfig(BaseModel):
    """Pipeline configuration."""

    use_gliner: bool = Field(default=True)
    use_dictionary: bool = Field(default=True)
    use_context: bool = Field(default=True)
    surface_forms_path: str | None = Field(default=None)
    blacklist_path: str | None = Field(default=None)


class ApiConfig(BaseModel):
    """API server configuration."""

    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000)
    workers: int = Field(default=1)


class DataConfig(BaseModel):
    """Data paths for indexing and setup."""

    rf2_root: str | None = Field(default=None)  # SNOMED RF2 release directory
    terms_parquet: str | None = Field(default=None)  # Output of extract-terms
    index_output_dir: str | None = Field(default=None)  # Index output directory
    train_annotations: str | None = Field(default=None)  # Training annotations CSV
    train_notes: str | None = Field(default=None)  # Training notes CSV
    # Athena/OMOP vocabulary paths (optional)
    athena_concept: str | None = Field(default=None)  # CONCEPT.csv from Athena
    athena_relationship: str | None = Field(default=None)  # CONCEPT_RELATIONSHIP.csv


class IndexingConfig(BaseModel):
    """Advanced indexing configuration."""

    use_ontology_sentences: bool = Field(default=False)  # Generate pseudo-sentences
    use_athena_synonyms: bool = Field(default=False)  # Include Athena/OMOP synonyms
    max_ontology_sentences: int = Field(default=10)  # Max sentences per concept


class Config(BaseModel):
    """Root configuration."""

    qdrant: QdrantConfig = Field(default_factory=QdrantConfig)
    models: ModelConfig = Field(default_factory=ModelConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)
    processing: ProcessingConfig = Field(default_factory=ProcessingConfig)
    gliner: GlinerConfig = Field(default_factory=GlinerConfig)
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)
    api: ApiConfig = Field(default_factory=ApiConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    indexing: IndexingConfig = Field(default_factory=IndexingConfig)


def _get_package_default_config() -> Path:
    """Get path to the default config bundled with the package."""
    files = importlib.resources.files("snomed_ct_entity_linking.configs")
    config_file = files / "default_config.yaml"
    with importlib.resources.as_file(config_file) as path:
        return path


def _load_yaml(path: Path) -> dict[str, Any]:
    """Load configuration from a YAML file."""
    with open(path) as f:
        return yaml.safe_load(f) or {}


def _apply_env_overrides(config_dict: dict[str, Any]) -> dict[str, Any]:
    """Apply environment variable overrides to config."""
    env_mappings = {
        "QDRANT_URL": ("qdrant", "url"),
        "QDRANT_API_KEY": ("qdrant", "api_key"),
        "QDRANT_COLLECTION": ("qdrant", "collection"),
        "KRISSBERT_MODEL": ("models", "krissbert"),
        "GLINER_MODEL_PATH": ("models", "gliner_path"),
        "DEVICE": ("processing", "device"),
        "BATCH_SIZE": ("processing", "batch_size"),
        "CONTEXT_WINDOW": ("search", "context_window"),
        "FETCH_LIMIT": ("search", "fetch_limit"),
        "TOP_K": ("search", "top_k"),
    }

    for env_var, (section, key) in env_mappings.items():
        value = os.environ.get(env_var)
        if value is not None:
            if section not in config_dict:
                config_dict[section] = {}
            # Convert to int if needed
            if key in ("batch_size", "context_window", "fetch_limit", "top_k", "timeout"):
                value = int(value)
            config_dict[section][key] = value

    return config_dict


def load_config(path: Path | str | None = None) -> Config:
    """
    Load configuration from YAML file with environment overrides.

    Args:
        path: Path to config file. If None, uses package default.

    Returns:
        Config object with all settings.

    Raises:
        FileNotFoundError: If path is provided but file doesn't exist.
    """
    if path is not None:
        config_path = Path(path)
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        config_dict = _load_yaml(config_path)
    else:
        config_dict = _load_yaml(_get_package_default_config())

    config_dict = _apply_env_overrides(config_dict)
    return Config(**config_dict)


# Global config instance (lazy loaded)
_config: Config | None = None


def get_config() -> Config:
    """Get the global config instance, loading if necessary."""
    global _config
    if _config is None:
        _config = load_config()
    return _config


def set_config(config: Config) -> None:
    """Set the global config instance."""
    global _config
    _config = config


def reset_config() -> None:
    """Reset the global config to force reload."""
    global _config
    _config = None
