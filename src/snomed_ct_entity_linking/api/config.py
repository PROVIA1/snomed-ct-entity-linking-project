"""
API configuration.

Wraps the main config system for API-specific settings.
Environment variables can still override via the main config.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict

from snomed_ct_entity_linking.config import get_config


class Settings(BaseSettings):
    """
    API settings.

    Most values are pulled from the main config.yaml.
    Only API-specific settings are defined here.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # API-only settings
    api_title: str = "SNOMED-CT Entity Linking API"
    api_version: str = "0.1.0"
    api_prefix: str = "/api/v1"
    debug: bool = False

    # Thread pool size for blocking model calls
    max_workers: int = 4

    # SNOMED graph (API-specific feature)
    snomed_graph_path: str = "research/data/snomedgraph/full_concept_graph.gml"

    # Feature flags
    enable_pipeline: bool = True
    enable_gliner: bool = True
    enable_dictionary: bool = True
    enable_concept_linking: bool = True
    enable_snomed_graph: bool = True

    @property
    def gliner_model_path(self) -> str | None:
        return get_config().models.gliner_path

    @property
    def entity_types_path(self) -> str | None:
        return get_config().models.entity_types_path

    @property
    def surface_forms_path(self) -> str | None:
        return get_config().pipeline.surface_forms_path

    @property
    def blacklist_path(self) -> str | None:
        return get_config().pipeline.blacklist_path

    @property
    def krissbert_model(self) -> str:
        return get_config().models.krissbert

    @property
    def gliner_threshold(self) -> float:
        return get_config().gliner.threshold

    @property
    def qdrant_url(self) -> str:
        return get_config().qdrant.url

    @property
    def qdrant_api_key(self) -> str | None:
        return get_config().qdrant.api_key

    @property
    def qdrant_collection(self) -> str:
        return get_config().qdrant.collection

    @property
    def top_k_candidates(self) -> int:
        return get_config().search.top_k

    @property
    def embedding_max_length(self) -> int:
        return get_config().search.max_length

    @property
    def embedding_batch_size(self) -> int:
        return get_config().processing.batch_size


settings = Settings()
