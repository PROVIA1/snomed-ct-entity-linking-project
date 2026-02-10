"""Tests for EntityLinkingPipeline."""

import json
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch


class TestEntityLinkingPipeline:
    """Tests for the EntityLinkingPipeline class."""

    @patch("snomed_ct_entity_linking.api.pipeline.load_config")
    @patch("snomed_ct_entity_linking.api.pipeline.Gliner")
    @patch("snomed_ct_entity_linking.api.pipeline.EntityLinker")
    @patch("snomed_ct_entity_linking.api.pipeline.SpanFilter")
    def test_init_loads_models(
        self, mock_filter, mock_linker, mock_gliner, mock_config
    ):
        """Test that __init__ loads all required models."""
        from snomed_ct_entity_linking.api.pipeline import EntityLinkingPipeline

        mock_config.return_value = MagicMock()

        pipeline = EntityLinkingPipeline(gliner_threshold=0.6)

        mock_gliner.assert_called_once_with(threshold=0.6)
        mock_linker.assert_called_once()
        mock_filter.assert_called_once()

    @patch("snomed_ct_entity_linking.api.pipeline.load_config")
    @patch("snomed_ct_entity_linking.api.pipeline.Gliner")
    @patch("snomed_ct_entity_linking.api.pipeline.EntityLinker")
    @patch("snomed_ct_entity_linking.api.pipeline.SpanFilter")
    def test_init_without_spotter(
        self, mock_filter, mock_linker, mock_gliner, mock_config
    ):
        """Test that pipeline works without AhoCorasickSpotter."""
        from snomed_ct_entity_linking.api.pipeline import EntityLinkingPipeline

        mock_config.return_value = MagicMock()

        pipeline = EntityLinkingPipeline(surface_forms_path=None)

        assert pipeline.spotter is None

    @patch("snomed_ct_entity_linking.api.pipeline.load_config")
    @patch("snomed_ct_entity_linking.api.pipeline.Gliner")
    @patch("snomed_ct_entity_linking.api.pipeline.EntityLinker")
    @patch("snomed_ct_entity_linking.api.pipeline.SpanFilter")
    def test_init_with_surface_forms(
        self, mock_filter, mock_linker, mock_gliner, mock_config, tmp_path
    ):
        """Test that pipeline loads AhoCorasickSpotter from surface forms."""
        from snomed_ct_entity_linking.api.pipeline import EntityLinkingPipeline

        mock_config.return_value = MagicMock()

        # Create surface forms file
        sf_path = tmp_path / "surface_forms.json"
        sf_path.write_text(json.dumps(["fever", "cough", "headache"]))

        pipeline = EntityLinkingPipeline(surface_forms_path=str(sf_path))

        assert pipeline.spotter is not None

    @patch("snomed_ct_entity_linking.api.pipeline.load_config")
    @patch("snomed_ct_entity_linking.api.pipeline.Gliner")
    @patch("snomed_ct_entity_linking.api.pipeline.EntityLinker")
    @patch("snomed_ct_entity_linking.api.pipeline.SpanFilter")
    @patch("snomed_ct_entity_linking.api.pipeline.load_blacklist")
    def test_init_with_blacklist(
        self, mock_load_bl, mock_filter, mock_linker, mock_gliner, mock_config
    ):
        """Test that pipeline loads blacklist."""
        from snomed_ct_entity_linking.api.pipeline import EntityLinkingPipeline

        mock_config.return_value = MagicMock()
        mock_load_bl.return_value = {"noisy", "term"}

        pipeline = EntityLinkingPipeline(blacklist_path="/path/to/blacklist.json")

        mock_load_bl.assert_called_once_with("/path/to/blacklist.json")


class TestPipelineLink:
    """Tests for pipeline.link() method."""

    @pytest.fixture
    def mock_pipeline(self):
        """Create a pipeline with mocked components."""
        with patch("snomed_ct_entity_linking.api.pipeline.load_config") as mock_config, \
             patch("snomed_ct_entity_linking.api.pipeline.Gliner") as mock_gliner_cls, \
             patch("snomed_ct_entity_linking.api.pipeline.EntityLinker") as mock_linker_cls, \
             patch("snomed_ct_entity_linking.api.pipeline.SpanFilter") as mock_filter_cls:

            mock_config.return_value = MagicMock()

            # Setup GLiNER mock
            mock_gliner = MagicMock()
            mock_gliner.predict.return_value = [
                MagicMock(start=10, end=20, text="chest pain", label="finding", score=0.9)
            ]
            mock_gliner_cls.return_value = mock_gliner

            # Setup EntityLinker mock
            mock_linker = MagicMock()
            mock_linker.link.return_value = [
                MagicMock(
                    start=10,
                    end=20,
                    mention="chest pain",
                    candidates=[
                        MagicMock(
                            concept_id="29857009",
                            score=0.95,
                            matched_term="chest pain",
                            semantic_tag="finding",
                            source="snomed",
                        )
                    ],
                )
            ]
            mock_linker_cls.return_value = mock_linker

            # Setup SpanFilter mock
            mock_filter = MagicMock()
            mock_filter.filter.return_value = (
                [{"note_id": "1", "start": 10, "end": 20, "text": "chest pain", "source": "gliner"}],
                [],  # dropped
            )
            mock_filter_cls.return_value = mock_filter

            from snomed_ct_entity_linking.api.pipeline import EntityLinkingPipeline
            pipeline = EntityLinkingPipeline()

            yield pipeline

    def test_link_returns_spans(self, mock_pipeline):
        """Test that link() returns spans with candidates."""
        result = mock_pipeline.link("note-001", "Patient has chest pain.")

        assert len(result) == 1
        assert result[0]["mention"] == "chest pain"
        assert len(result[0]["candidates"]) == 1

    def test_link_empty_text_returns_empty(self, mock_pipeline):
        """Test that link() with empty text returns empty list."""
        mock_pipeline.gliner.predict.return_value = []
        mock_pipeline.filter.filter.return_value = ([], [])
        mock_pipeline.linker.link.return_value = []

        result = mock_pipeline.link("note-001", "")

        assert result == []


class TestPipelineLinkText:
    """Tests for pipeline.link_text() method."""

    @patch("snomed_ct_entity_linking.api.pipeline.load_config")
    @patch("snomed_ct_entity_linking.api.pipeline.Gliner")
    @patch("snomed_ct_entity_linking.api.pipeline.EntityLinker")
    @patch("snomed_ct_entity_linking.api.pipeline.SpanFilter")
    def test_link_text_returns_candidates(
        self, mock_filter, mock_linker_cls, mock_gliner, mock_config
    ):
        """Test that link_text() returns candidates."""
        from snomed_ct_entity_linking.api.pipeline import EntityLinkingPipeline

        mock_config.return_value = MagicMock()

        # Setup linker mock
        mock_linker = MagicMock()
        mock_linker.link_text.return_value = [
            MagicMock(
                concept_id="22298006",
                score=0.92,
                matched_term="myocardial infarction",
                semantic_tag="disorder",
                source="snomed",
            )
        ]
        mock_linker_cls.return_value = mock_linker

        pipeline = EntityLinkingPipeline()
        result = pipeline.link_text("myocardial infarction")

        assert len(result) == 1
        assert result[0]["concept_id"] == "22298006"

    @patch("snomed_ct_entity_linking.api.pipeline.load_config")
    @patch("snomed_ct_entity_linking.api.pipeline.Gliner")
    @patch("snomed_ct_entity_linking.api.pipeline.EntityLinker")
    @patch("snomed_ct_entity_linking.api.pipeline.SpanFilter")
    def test_link_text_respects_topk(
        self, mock_filter, mock_linker_cls, mock_gliner, mock_config
    ):
        """Test that link_text() passes topk to linker."""
        from snomed_ct_entity_linking.api.pipeline import EntityLinkingPipeline

        mock_config.return_value = MagicMock()

        mock_linker = MagicMock()
        mock_linker.link_text.return_value = []
        mock_linker_cls.return_value = mock_linker

        pipeline = EntityLinkingPipeline(topk=5)
        pipeline.link_text("test", topk=20)

        mock_linker.link_text.assert_called_once_with("test", topk=20)
