"""Tests for config module."""

from pathlib import Path
from unittest.mock import mock_open, patch

from snomed_ct_entity_linking.config import ApiConfig, Config, load_config


class TestApiConfig:
    """Tests for ApiConfig dataclass."""

    def test_default_values(self):
        """Test ApiConfig default values."""
        config = ApiConfig()

        assert config.gliner_threshold == 0.5
        assert config.gliner_labels is None
        assert config.topk == 10
        assert config.surface_forms is None
        assert config.blacklist is None

    def test_custom_values(self):
        """Test ApiConfig with custom values."""
        config = ApiConfig(
            gliner_threshold=0.7,
            gliner_labels=["finding", "procedure"],
            topk=20,
            surface_forms="/path/to/sf.json",
            blacklist="/path/to/bl.json",
        )

        assert config.gliner_threshold == 0.7
        assert config.gliner_labels == ["finding", "procedure"]
        assert config.topk == 20
        assert config.surface_forms == "/path/to/sf.json"
        assert config.blacklist == "/path/to/bl.json"


class TestConfigFromYaml:
    """Tests for Config.from_yaml() method."""

    def test_load_config_with_api_section(self):
        """Test that config loads api section correctly."""
        yaml_content = """
data:
  snomed:
    concept_file: "concept.txt"
    description_file: "description.txt"
  physionet:
    train_notes: "train.csv"
    train_annotations: "train_ann.csv"
    test_notes: "test.csv"
    test_annotations: "test_ann.csv"
  athena:
    concept_file: "CONCEPT.csv"
    relationship_file: "CONCEPT_RELATIONSHIP.csv"
  terms_parquet: "terms.parquet"

models:
  gliner: "model/gliner"
  krissbert: "model/krissbert"

infrastructure:
  qdrant_url: "http://localhost:6333"
  qdrant_collection: "test"

api:
  gliner_threshold: 0.6
  gliner_labels:
    - procedure
    - finding
  topk: 15
  surface_forms: "data/sf.json"
  blacklist: "data/bl.json"
"""
        with (
            patch("builtins.open", mock_open(read_data=yaml_content)),
            patch("pathlib.Path.exists", return_value=True),
        ):
            config = Config.from_yaml(Path("/fake/config.yaml"))

        assert config.api is not None
        assert config.api.gliner_threshold == 0.6
        assert config.api.gliner_labels == ["procedure", "finding"]
        assert config.api.topk == 15
        assert config.api.surface_forms == "data/sf.json"
        assert config.api.blacklist == "data/bl.json"

    def test_load_config_without_api_section(self):
        """Test that config works without api section."""
        yaml_content = """
data:
  snomed:
    concept_file: "concept.txt"
    description_file: "description.txt"
  physionet:
    train_notes: "train.csv"
    train_annotations: "train_ann.csv"
    test_notes: "test.csv"
    test_annotations: "test_ann.csv"
  athena:
    concept_file: "CONCEPT.csv"
    relationship_file: "CONCEPT_RELATIONSHIP.csv"
  terms_parquet: "terms.parquet"

models:
  gliner: "model/gliner"
  krissbert: "model/krissbert"

infrastructure:
  qdrant_url: "http://localhost:6333"
  qdrant_collection: "test"
"""
        with (
            patch("builtins.open", mock_open(read_data=yaml_content)),
            patch("pathlib.Path.exists", return_value=True),
        ):
            config = Config.from_yaml(Path("/fake/config.yaml"))

        assert config.api is None

    def test_load_config_with_null_api_values(self):
        """Test that config handles null api values."""
        yaml_content = """
data:
  snomed:
    concept_file: "concept.txt"
    description_file: "description.txt"
  physionet:
    train_notes: "train.csv"
    train_annotations: "train_ann.csv"
    test_notes: "test.csv"
    test_annotations: "test_ann.csv"
  athena:
    concept_file: "CONCEPT.csv"
    relationship_file: "CONCEPT_RELATIONSHIP.csv"
  terms_parquet: "terms.parquet"

models:
  gliner: "model/gliner"
  krissbert: "model/krissbert"

infrastructure:
  qdrant_url: "http://localhost:6333"
  qdrant_collection: "test"

api:
  gliner_threshold: 0.5
  gliner_labels: null
  topk: 10
  surface_forms: null
  blacklist: null
"""
        with (
            patch("builtins.open", mock_open(read_data=yaml_content)),
            patch("pathlib.Path.exists", return_value=True),
        ):
            config = Config.from_yaml(Path("/fake/config.yaml"))

        assert config.api is not None
        assert config.api.gliner_labels is None
        assert config.api.surface_forms is None
        assert config.api.blacklist is None


class TestLoadConfigFunction:
    """Tests for load_config() convenience function."""

    def test_load_config_uses_default_path(self):
        """Test that load_config uses default config path."""
        # This test verifies the actual config file loads correctly
        config = load_config()

        assert config is not None
        assert config.data is not None
        assert config.models is not None
        assert config.infrastructure is not None

    def test_load_config_has_api_section(self):
        """Test that default config has api section."""
        config = load_config()

        assert config.api is not None
        assert config.api.gliner_threshold == 0.5
        assert config.api.topk == 10
