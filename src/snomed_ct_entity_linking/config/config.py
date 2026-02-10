import os
from dataclasses import dataclass
from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = CONFIG_DIR / "config.yaml"


@dataclass
class PhysionetConfig:
    train_notes: str
    train_annotations: str
    test_notes: str
    test_annotations: str


@dataclass
class AthenaConfig:
    concept_file: str
    relationship_file: str


@dataclass
class SnomedConfig:
    concept_file: str
    description_file: str
    relationship_file: str | None = None
    text_definition_file: str | None = None


@dataclass
class DataConfig:
    snomed: SnomedConfig
    physionet: PhysionetConfig
    athena: AthenaConfig
    terms_parquet: str


@dataclass
class ModelsConfig:
    gliner: str
    krissbert: str
    gliner_local: str | None = None


@dataclass
class InfrastructureConfig:
    qdrant_url: str
    qdrant_collection: str


@dataclass
class ApiConfig:
    gliner_threshold: float = 0.5
    gliner_labels: list[str] | None = None
    topk: int = 10
    surface_forms: str | None = None
    blacklist: str | None = None


@dataclass
class Config:
    data: DataConfig
    models: ModelsConfig
    infrastructure: InfrastructureConfig
    api: ApiConfig | None = None

    @classmethod
    def from_yaml(cls, path: Path | None = None) -> "Config":
        """Load configuration from YAML file."""
        config_path = path or Path(os.getenv("CONFIG_PATH", str(DEFAULT_CONFIG_PATH)))

        with open(config_path) as f:
            raw = yaml.safe_load(f)

        # Parse optional API config
        api_config = None
        if "api" in raw and raw["api"]:
            api_raw = raw["api"]
            api_config = ApiConfig(
                gliner_threshold=api_raw.get("gliner_threshold", 0.5),
                gliner_labels=api_raw.get("gliner_labels"),
                topk=api_raw.get("topk", 10),
                surface_forms=api_raw.get("surface_forms"),
                blacklist=api_raw.get("blacklist"),
            )

        return cls(
            data=DataConfig(
                snomed=SnomedConfig(**raw["data"]["snomed"]),
                physionet=PhysionetConfig(**raw["data"]["physionet"]),
                athena=AthenaConfig(**raw["data"]["athena"]),
                terms_parquet=raw["data"]["terms_parquet"],
            ),
            models=ModelsConfig(
                gliner=raw["models"]["gliner"],
                krissbert=raw["models"]["krissbert"],
                gliner_local=raw["models"].get("gliner_local"),
            ),
            infrastructure=InfrastructureConfig(**raw["infrastructure"]),
            api=api_config,
        )


def load_config(path: Path | None = None) -> Config:
    """Convenience function to load configuration."""
    return Config.from_yaml(path)
