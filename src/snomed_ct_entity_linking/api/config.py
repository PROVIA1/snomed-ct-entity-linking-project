"""
Application configuration using pydantic-settings.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # API settings
    api_title: str = "SNOMED-CT Entity Linking API"
    api_version: str = "0.1.0"
    api_prefix: str = "/api/v1"
    debug: bool = False

    # Model paths for mention detection
    gliner_model_path: str | None = None
    entity_types_path: str | None = None
    surface_forms_path: str | None = None
    blacklist_path: str | None = None
    bm25_encoder_path: str | None = None

    # SapBERT model
    sapbert_model: str = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"

    # SNOMED graph
    snomed_graph_path: str = "research/data/snomedgraph/full_concept_graph.gml"

    # Feature flags
    enable_pipeline: bool = True
    enable_gliner: bool = True
    enable_dictionary: bool = True
    enable_concept_linking: bool = True
    enable_snomed_graph: bool = True

    # GLiNER settings
    gliner_threshold: float = 0.5

    # Qdrant settings
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_collection: str = "snomed_terms_sapbert_hybrid"

    # Inference settings
    max_workers: int = 4  # Thread pool size for blocking model calls
    top_k_candidates: int = 5
    embedding_max_length: int = 64
    embedding_batch_size: int = 128


settings = Settings()
