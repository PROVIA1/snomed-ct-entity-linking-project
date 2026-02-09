"""Tests for the merging module."""

import pytest

from snomed_ct_entity_linking.merging import (
    deduplicate_spans,
    merge_predictions,
    normalize_prediction_schema,
)


class TestNormalizePredictionSchema:
    """Tests for prediction schema normalization."""

    def test_converts_mention_to_text(self):
        """'mention' key is converted to 'text'."""
        preds = [{"note_id": "1", "start": 0, "end": 5, "mention": "fever"}]
        result = normalize_prediction_schema(preds)
        assert result[0]["text"] == "fever"

    def test_preserves_existing_text(self):
        """'text' key is preserved."""
        preds = [{"note_id": "1", "start": 0, "end": 5, "text": "cough"}]
        result = normalize_prediction_schema(preds)
        assert result[0]["text"] == "cough"

    def test_adds_source_tag(self):
        """Source tag is added when not present."""
        preds = [{"note_id": "1", "start": 0, "end": 5, "text": "pain"}]
        result = normalize_prediction_schema(preds, source="gliner")
        assert result[0]["source"] == "gliner"

    def test_preserves_existing_source(self):
        """Existing source is not overwritten."""
        preds = [{"note_id": "1", "start": 0, "end": 5, "text": "pain", "source": "aho"}]
        result = normalize_prediction_schema(preds, source="gliner")
        assert result[0]["source"] == "aho"

    def test_adds_default_graph_type(self):
        """graph_type defaults to empty string."""
        preds = [{"note_id": "1", "start": 0, "end": 5, "text": "test"}]
        result = normalize_prediction_schema(preds)
        assert result[0]["graph_type"] == ""

    def test_preserves_existing_graph_type(self):
        """Existing graph_type is preserved."""
        preds = [
            {"note_id": "1", "start": 0, "end": 5, "text": "test", "graph_type": "finding"}
        ]
        result = normalize_prediction_schema(preds)
        assert result[0]["graph_type"] == "finding"

    def test_filters_empty_text(self):
        """Empty text spans are filtered out."""
        preds = [
            {"note_id": "1", "start": 0, "end": 5, "text": ""},
            {"note_id": "1", "start": 10, "end": 15, "text": "   "},
            {"note_id": "1", "start": 20, "end": 25, "text": "valid"},
        ]
        result = normalize_prediction_schema(preds)
        assert len(result) == 1
        assert result[0]["text"] == "valid"

    def test_strips_whitespace_from_text(self):
        """Text is stripped of leading/trailing whitespace."""
        preds = [{"note_id": "1", "start": 0, "end": 5, "text": "  padded  "}]
        result = normalize_prediction_schema(preds)
        assert result[0]["text"] == "padded"

    def test_empty_input(self):
        """Empty input returns empty list."""
        assert normalize_prediction_schema([]) == []

    def test_does_not_mutate_input(self):
        """Original predictions are not modified."""
        preds = [{"note_id": "1", "start": 0, "end": 5, "mention": "test"}]
        normalize_prediction_schema(preds, source="new")
        assert "text" not in preds[0]
        assert "source" not in preds[0]


class TestMergePredictions:
    """Tests for merging predictions from multiple sources."""

    def test_combines_sources(self):
        """Predictions from multiple sources are combined."""
        gliner_preds = [
            {"note_id": "1", "start": 0, "end": 5, "text": "fever"},
        ]
        aho_preds = [
            {"note_id": "1", "start": 10, "end": 15, "text": "cough"},
        ]

        result = merge_predictions(
            [gliner_preds, aho_preds], source_names=["gliner", "aho"]
        )
        assert len(result) == 2

    def test_adds_source_tags(self):
        """Each source gets its source tag."""
        source1 = [{"note_id": "1", "start": 0, "end": 5, "text": "a"}]
        source2 = [{"note_id": "1", "start": 10, "end": 15, "text": "b"}]

        result = merge_predictions([source1, source2], source_names=["s1", "s2"])

        sources = {r["source"] for r in result}
        assert sources == {"s1", "s2"}

    def test_default_source_names(self):
        """Default source names are source_0, source_1, etc."""
        source1 = [{"note_id": "1", "start": 0, "end": 5, "text": "a"}]
        source2 = [{"note_id": "1", "start": 10, "end": 15, "text": "b"}]

        result = merge_predictions([source1, source2])

        sources = {r["source"] for r in result}
        assert sources == {"source_0", "source_1"}

    def test_mismatched_source_names_raises(self):
        """Mismatched source_names length raises ValueError."""
        with pytest.raises(ValueError, match="must match"):
            merge_predictions([[{}], [{}]], source_names=["only_one"])

    def test_empty_sources(self):
        """Empty source lists work correctly."""
        result = merge_predictions([[], [{"note_id": "1", "start": 0, "end": 5, "text": "x"}]])
        assert len(result) == 1

    def test_normalizes_all_sources(self):
        """All sources go through normalization."""
        source = [{"note_id": "1", "start": 0, "end": 5, "mention": "test"}]
        result = merge_predictions([source])
        assert "text" in result[0]


class TestDeduplicateSpans:
    """Tests for span deduplication."""

    def test_keeps_longest_overlapping(self):
        """Longest span wins when overlapping."""
        spans = [
            {"note_id": "1", "start": 0, "end": 10, "text": "long span"},
            {"note_id": "1", "start": 0, "end": 5, "text": "short"},
        ]
        kept, removed = deduplicate_spans(spans)

        assert len(kept) == 1
        assert removed == 1
        assert kept[0]["text"] == "long span"

    def test_keeps_all_non_overlapping(self):
        """Non-overlapping spans are all kept."""
        spans = [
            {"note_id": "1", "start": 0, "end": 5, "text": "first"},
            {"note_id": "1", "start": 10, "end": 15, "text": "second"},
            {"note_id": "1", "start": 20, "end": 25, "text": "third"},
        ]
        kept, removed = deduplicate_spans(spans)

        assert len(kept) == 3
        assert removed == 0

    def test_handles_adjacent_spans(self):
        """Adjacent spans (no overlap) are both kept."""
        spans = [
            {"note_id": "1", "start": 0, "end": 5, "text": "first"},
            {"note_id": "1", "start": 5, "end": 10, "text": "second"},
        ]
        kept, removed = deduplicate_spans(spans)

        assert len(kept) == 2
        assert removed == 0

    def test_separates_by_note_id(self):
        """Spans in different notes don't overlap."""
        spans = [
            {"note_id": "1", "start": 0, "end": 10, "text": "note1"},
            {"note_id": "2", "start": 0, "end": 10, "text": "note2"},
        ]
        kept, removed = deduplicate_spans(spans)

        assert len(kept) == 2
        assert removed == 0

    def test_sorts_output_by_position(self):
        """Output is sorted by note_id, start, end."""
        spans = [
            {"note_id": "2", "start": 10, "end": 15, "text": "c"},
            {"note_id": "1", "start": 20, "end": 25, "text": "b"},
            {"note_id": "1", "start": 0, "end": 5, "text": "a"},
        ]
        kept, _ = deduplicate_spans(spans)

        assert kept[0]["text"] == "a"
        assert kept[1]["text"] == "b"
        assert kept[2]["text"] == "c"

    def test_highest_score_strategy(self):
        """highest_score strategy keeps highest scoring."""
        spans = [
            {"note_id": "1", "start": 0, "end": 5, "text": "low", "score": 0.3},
            {"note_id": "1", "start": 0, "end": 5, "text": "high", "score": 0.9},
        ]
        kept, removed = deduplicate_spans(spans, strategy="highest_score")

        assert len(kept) == 1
        assert kept[0]["text"] == "high"

    def test_highest_score_requires_score_key(self):
        """highest_score strategy raises if score key missing."""
        spans = [{"note_id": "1", "start": 0, "end": 5, "text": "no_score"}]
        with pytest.raises(ValueError, match="'score' key"):
            deduplicate_spans(spans, strategy="highest_score")

    def test_empty_input(self):
        """Empty input returns empty list."""
        kept, removed = deduplicate_spans([])
        assert kept == []
        assert removed == 0

    def test_removes_invalid_spans(self):
        """Spans with end <= start are removed."""
        spans = [
            {"note_id": "1", "start": 5, "end": 5, "text": "zero_length"},
            {"note_id": "1", "start": 10, "end": 8, "text": "negative"},
            {"note_id": "1", "start": 0, "end": 5, "text": "valid"},
        ]
        kept, removed = deduplicate_spans(spans)

        assert len(kept) == 1
        assert removed == 2
        assert kept[0]["text"] == "valid"

    def test_tie_break_by_start_position(self):
        """Equal length spans: earlier start wins."""
        spans = [
            {"note_id": "1", "start": 5, "end": 10, "text": "later"},
            {"note_id": "1", "start": 3, "end": 8, "text": "earlier"},
        ]
        kept, removed = deduplicate_spans(spans)

        # Both same length, they overlap, earlier start wins
        assert len(kept) == 1
        assert kept[0]["text"] == "earlier"

    def test_complex_overlapping_scenario(self):
        """Complex scenario with multiple overlapping spans."""
        # Spans: [0-20], [5-15], [10-25], [30-35]
        # Longest is [10-25] (15 chars), then [0-20] (20 chars)
        # Actually [0-20] is longest. Let's recalculate:
        # [0-20] = 20 chars, [10-25] = 15 chars, [5-15] = 10 chars
        # [0-20] should win, then [30-35] (no overlap)
        spans = [
            {"note_id": "1", "start": 5, "end": 15, "text": "medium"},
            {"note_id": "1", "start": 0, "end": 20, "text": "longest"},
            {"note_id": "1", "start": 10, "end": 25, "text": "second_longest"},
            {"note_id": "1", "start": 30, "end": 35, "text": "separate"},
        ]
        kept, removed = deduplicate_spans(spans)

        texts = {s["text"] for s in kept}
        assert "longest" in texts
        assert "separate" in texts
        assert len(kept) == 2
