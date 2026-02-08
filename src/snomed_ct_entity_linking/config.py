"""
Configuration management for SNOMED-CT Entity Linking.

Loads configuration from YAML files with environment variable overrides.
"""

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

# Default config file locations (checked in order)
CONFIG_SEARCH_PATHS = [
    Path("config.yaml"),
    Path("config/config.yaml"),
    Path.home() / ".snomed_entity_linking" / "config.yaml",
]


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


class Config(BaseModel):
    """Root configuration."""

    qdrant: QdrantConfig = Field(default_factory=QdrantConfig)
    models: ModelConfig = Field(default_factory=ModelConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)
    processing: ProcessingConfig = Field(default_factory=ProcessingConfig)
    gliner: GlinerConfig = Field(default_factory=GlinerConfig)
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)
    api: ApiConfig = Field(default_factory=ApiConfig)


def find_config_file() -> Path | None:
    """Find the first existing config file from search paths."""
    # Check environment variable first
    env_path = os.environ.get("SNOMED_CONFIG")
    if env_path:
        path = Path(env_path)
        if path.exists():
            return path

    # Check default paths
    for path in CONFIG_SEARCH_PATHS:
        if path.exists():
            return path

    return None


def load_yaml_config(path: Path) -> dict[str, Any]:
    """Load configuration from a YAML file."""
    with open(path) as f:
        return yaml.safe_load(f) or {}


def apply_env_overrides(config_dict: dict[str, Any]) -> dict[str, Any]:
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
        path: Optional path to config file. If None, searches default locations.

    Returns:
        Config object with all settings.
    """
    config_dict: dict[str, Any] = {}

    # Find and load config file
    if path is not None:
        config_path = Path(path)
        if config_path.exists():
            config_dict = load_yaml_config(config_path)
    else:
        config_path = find_config_file()
        if config_path is not None:
            config_dict = load_yaml_config(config_path)

    # Apply environment overrides
    config_dict = apply_env_overrides(config_dict)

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
