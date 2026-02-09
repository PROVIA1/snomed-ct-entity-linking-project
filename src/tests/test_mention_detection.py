import pytest
from snomed_ct_entity_linking.types import GlinerPrediction
from snomed_ct_entity_linking.utils import (
    clean_mention_whitespace,
    align_offset_with_surface_form,
    prune_overlapping_spans,
    chunk_text,
)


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
