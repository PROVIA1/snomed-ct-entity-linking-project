from unittest.mock import MagicMock, patch

import pytest

from snomed_ct_entity_linking.types import GlinerPrediction
from snomed_ct_entity_linking.utils import (
    clean_mention_whitespace,
    align_offset_with_surface_form,
    prune_overlapping_spans,
    chunk_text,
    normalize_whitespace,
    build_normalization_map,
)
from snomed_ct_entity_linking.mention_detection import AhoCorasickSpotter, Gliner
from snomed_ct_entity_linking.data import extract_surface_forms


class TestCleanMentionWhitespace:

    def test_normalizes_whitespace(self):
        assert clean_mention_whitespace("  type  2\n\tdiabetes  ") == "type 2 diabetes"

    def test_empty_string(self):
        assert clean_mention_whitespace("   ") == ""


class TestAlignOffsetWithSurfaceForm:

    def test_trims_whitespace_and_punctuation(self):
        text = 'The ("diabetes") is here'
        start, end, mention = align_offset_with_surface_form(text, 4, 16)
        assert mention == "diabetes"

    def test_punctuation_trimming_disabled(self):
        text = "(diabetes)"
        start, end, mention = align_offset_with_surface_form(text, 0, 10, trim_punctuation=False)
        assert "(" in mention

    def test_invalid_range(self):
        start, end, mention = align_offset_with_surface_form("text", 5, 3)
        assert mention == ""


class TestPruneOverlappingSpans:

    def test_overlapping_keeps_longest(self):
        predictions = [
            GlinerPrediction(start=0, end=5, text="heart", label="disease", score=0.9),
            GlinerPrediction(start=0, end=13, text="heart failure", label="disease", score=0.8),
        ]
        result = prune_overlapping_spans(predictions)
        assert len(result) == 1
        assert result[0].text == "heart failure"

    def test_non_overlapping_keeps_all_sorted(self):
        predictions = [
            GlinerPrediction(start=20, end=25, text="later", label="x", score=0.9),
            GlinerPrediction(start=0, end=5, text="first", label="x", score=0.8),
        ]
        result = prune_overlapping_spans(predictions)
        assert len(result) == 2
        assert result[0].start < result[1].start


class TestChunkText:

    def test_chunks_with_overlap(self):
        text = "a" * 200
        chunks = chunk_text(text, max_chars=100, overlap=20)
        assert len(chunks) > 1
        assert chunks[1][0] == 80  # Second chunk starts at 100 - 20

    def test_chunk_text_matches_indices(self):
        text = "Hello world, this is a test"
        for start, end, chunk in chunk_text(text, max_chars=15, overlap=5):
            assert text[start:end] == chunk


class TestNormalizeWhitespace:

    def test_collapses_multiple_spaces(self):
        assert normalize_whitespace("hello   world") == "hello world"

    def test_converts_newlines_to_spaces(self):
        assert normalize_whitespace("hello\nworld") == "hello world"

    def test_converts_tabs_to_spaces(self):
        assert normalize_whitespace("hello\t\tworld") == "hello world"

    def test_strips_leading_trailing(self):
        assert normalize_whitespace("  hello world  ") == "hello world"


class TestBuildNormalizationMap:

    def test_maps_positions_correctly(self):
        text = "hello  world"  # Two spaces
        norm, pos_map = build_normalization_map(text)
        assert norm == "hello world"  # Collapsed to one space
        # Position 6 in normalized (w) should map to position 7 in original
        assert pos_map[6] == 7

    def test_handles_newlines(self):
        text = "hello\n\nworld"
        norm, pos_map = build_normalization_map(text)
        assert norm == "hello world"


class TestExtractSurfaceForms:

    def test_extracts_normalized_forms(self):
        notes = [{"note_id": "1", "text": "Patient has Chest Pain and fever."}]
        annotations = [
            {"note_id": "1", "start": 12, "end": 22, "concept_id": "123"},  # "Chest Pain"
        ]
        forms = extract_surface_forms(notes, annotations, min_length=1)
        assert "chest pain" in forms  # Lowercased

    def test_respects_min_length(self):
        notes = [{"note_id": "1", "text": "A B C pain"}]
        annotations = [
            {"note_id": "1", "start": 0, "end": 1, "concept_id": "1"},  # "A"
            {"note_id": "1", "start": 6, "end": 10, "concept_id": "2"},  # "pain"
        ]
        forms = extract_surface_forms(notes, annotations, min_length=2)
        assert "a" not in forms
        assert "pain" in forms

    def test_skips_invalid_bounds(self):
        notes = [{"note_id": "1", "text": "hello"}]
        annotations = [
            {"note_id": "1", "start": -1, "end": 3, "concept_id": "1"},  # Invalid
            {"note_id": "1", "start": 0, "end": 100, "concept_id": "2"},  # Beyond text
        ]
        forms = extract_surface_forms(notes, annotations, min_length=1)
        assert len(forms) == 0


class TestAhoCorasickSpotter:

    def test_spots_exact_matches(self):
        spotter = AhoCorasickSpotter()
        spotter.add_forms({"diabetes", "chest pain"})
        spotter.build()

        matches = spotter.spot("Patient has diabetes and chest pain.")
        texts = {m["text"].lower() for m in matches}
        assert "diabetes" in texts
        assert "chest pain" in texts

    def test_handles_whitespace_normalization(self):
        spotter = AhoCorasickSpotter()
        spotter.add_forms({"chest pain"})  # Single space
        spotter.build()

        # Text has newline instead of space
        matches = spotter.spot("Patient has chest\npain.")
        assert len(matches) == 1
        assert matches[0]["text"] == "chest\npain"

    def test_respects_word_boundaries(self):
        spotter = AhoCorasickSpotter(require_boundaries=True)
        spotter.add_forms({"pain"})
        spotter.build()

        matches = spotter.spot("painful condition")
        assert len(matches) == 0  # "pain" is not at word boundary

        matches = spotter.spot("chest pain today")
        assert len(matches) == 1

    def test_no_boundaries_mode(self):
        spotter = AhoCorasickSpotter(require_boundaries=False)
        spotter.add_forms({"pain"})
        spotter.build()

        matches = spotter.spot("painful condition")
        assert len(matches) == 1  # Matches "pain" in "painful"

    def test_keeps_longest_on_overlap(self):
        spotter = AhoCorasickSpotter()
        spotter.add_forms({"diabetes", "type 2 diabetes"})
        spotter.build()

        matches = spotter.spot("Patient has type 2 diabetes.")
        assert len(matches) == 1
        assert "type 2 diabetes" in matches[0]["text"].lower()

    def test_returns_original_positions(self):
        spotter = AhoCorasickSpotter()
        spotter.add_forms({"pain"})
        spotter.build()

        text = "chest pain here"
        matches = spotter.spot(text)
        assert len(matches) == 1
        assert text[matches[0]["start"]:matches[0]["end"]] == "pain"

    def test_raises_if_not_built(self):
        spotter = AhoCorasickSpotter()
        spotter.add_forms({"test"})
        # Forgot to call build()
        with pytest.raises(RuntimeError, match="not built"):
            spotter.spot("test text")


class TestGliner:
    """Tests for Gliner class using mocked model."""

    @pytest.fixture
    def mock_gliner_model(self):
        """Create a mock GLiNER model."""
        mock_model = MagicMock()
        mock_model.predict_entities = MagicMock(return_value=[])
        return mock_model

    @patch("snomed_ct_entity_linking.mention_detection.GLiNER")
    @patch("snomed_ct_entity_linking.mention_detection.load_config")
    def test_uses_explicit_model_path(self, mock_config, mock_gliner_cls):
        """Explicit model_path parameter is used over config."""
        mock_config.return_value.models.gliner = "config/default/path"
        mock_gliner_cls.from_pretrained.return_value = MagicMock()

        gliner = Gliner(model_path="explicit/model/path")

        assert gliner.model_path == "explicit/model/path"
        mock_gliner_cls.from_pretrained.assert_called_once_with("explicit/model/path")

    @patch("snomed_ct_entity_linking.mention_detection.GLiNER")
    @patch("snomed_ct_entity_linking.mention_detection.load_config")
    def test_falls_back_to_config_path(self, mock_config, mock_gliner_cls):
        """Falls back to config path when model_path is None."""
        mock_config.return_value.models.gliner = "config/default/path"
        mock_gliner_cls.from_pretrained.return_value = MagicMock()

        gliner = Gliner(model_path=None)

        assert gliner.model_path == "config/default/path"
        mock_gliner_cls.from_pretrained.assert_called_once_with("config/default/path")

    @patch("snomed_ct_entity_linking.mention_detection.GLiNER")
    @patch("snomed_ct_entity_linking.mention_detection.load_config")
    def test_stores_threshold(self, mock_config, mock_gliner_cls):
        """Threshold parameter is stored correctly."""
        mock_config.return_value.models.gliner = "path"
        mock_gliner_cls.from_pretrained.return_value = MagicMock()

        gliner = Gliner(model_path="path", threshold=0.7)

        assert gliner.threshold == 0.7

    @patch("snomed_ct_entity_linking.mention_detection.GLiNER")
    @patch("snomed_ct_entity_linking.mention_detection.load_config")
    def test_predict_returns_empty_for_empty_text(self, mock_config, mock_gliner_cls):
        """Predict returns empty list for empty or whitespace-only text."""
        mock_config.return_value.models.gliner = "path"
        mock_model = MagicMock()
        mock_gliner_cls.from_pretrained.return_value = mock_model

        gliner = Gliner(model_path="path")

        assert gliner.predict("", ["label"]) == []
        assert gliner.predict("   ", ["label"]) == []
        assert gliner.predict(None, ["label"]) == []

    @patch("snomed_ct_entity_linking.mention_detection.GLiNER")
    @patch("snomed_ct_entity_linking.mention_detection.load_config")
    def test_predict_extracts_entities(self, mock_config, mock_gliner_cls):
        """Predict extracts and returns entities from model."""
        mock_config.return_value.models.gliner = "path"
        mock_model = MagicMock()
        mock_model.predict_entities.return_value = [
            {"start": 12, "end": 20, "text": "diabetes", "label": "finding", "score": 0.95},
        ]
        mock_gliner_cls.from_pretrained.return_value = mock_model

        gliner = Gliner(model_path="path", threshold=0.5)
        text = "Patient has diabetes mellitus."
        results = gliner.predict(text, ["finding"])

        assert len(results) == 1
        assert results[0].text == "diabetes"
        assert results[0].label == "finding"
        assert results[0].score == 0.95

    @patch("snomed_ct_entity_linking.mention_detection.GLiNER")
    @patch("snomed_ct_entity_linking.mention_detection.load_config")
    def test_predict_prunes_overlapping_spans(self, mock_config, mock_gliner_cls):
        """Overlapping predictions are pruned, keeping longest."""
        mock_config.return_value.models.gliner = "path"
        mock_model = MagicMock()
        mock_model.predict_entities.return_value = [
            {"start": 0, "end": 5, "text": "chest", "label": "body", "score": 0.8},
            {"start": 0, "end": 10, "text": "chest pain", "label": "finding", "score": 0.9},
        ]
        mock_gliner_cls.from_pretrained.return_value = mock_model

        gliner = Gliner(model_path="path")
        results = gliner.predict("chest pain is severe", ["finding", "body"])

        assert len(results) == 1
        assert results[0].text == "chest pain"

    @patch("snomed_ct_entity_linking.mention_detection.GLiNER")
    @patch("snomed_ct_entity_linking.mention_detection.load_config")
    def test_predict_handles_whitespace_in_mentions(self, mock_config, mock_gliner_cls):
        """Whitespace in mentions is normalized."""
        mock_config.return_value.models.gliner = "path"
        mock_model = MagicMock()
        mock_model.predict_entities.return_value = [
            {"start": 0, "end": 12, "text": "type  2\n dm", "label": "finding", "score": 0.9},
        ]
        mock_gliner_cls.from_pretrained.return_value = mock_model

        gliner = Gliner(model_path="path")
        text = "type  2\n dm is common"
        results = gliner.predict(text, ["finding"])

        assert len(results) == 1
        # clean_mention_whitespace normalizes internal whitespace
        assert "  " not in results[0].text
        assert "\n" not in results[0].text
