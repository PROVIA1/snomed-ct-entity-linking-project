"""Tests for the blacklist module."""

import json
import tempfile
from pathlib import Path

import pytest

from snomed_ct_entity_linking.blacklist import (
    compute_span_iou,
    compute_term_precision,
    filter_by_blacklist,
    generate_blacklist,
    load_blacklist,
    save_blacklist,
)


class TestComputeSpanIou:
    """Tests for IoU computation between spans."""

    def test_full_overlap_identical_spans(self):
        """Identical spans have IoU of 1.0."""
        assert compute_span_iou(0, 10, 0, 10) == 1.0

    def test_full_overlap_one_contains_other(self):
        """When one span contains the other, IoU < 1.0."""
        # Span 1 contains span 2
        iou = compute_span_iou(0, 20, 5, 15)
        # Intersection = 10, Union = 20
        assert iou == 0.5

    def test_partial_overlap(self):
        """Partially overlapping spans."""
        # [0, 10) and [5, 15) -> intersection = 5, union = 15
        iou = compute_span_iou(0, 10, 5, 15)
        assert abs(iou - 5 / 15) < 0.001

    def test_no_overlap_adjacent(self):
        """Adjacent spans have no overlap."""
        assert compute_span_iou(0, 5, 5, 10) == 0.0

    def test_no_overlap_separated(self):
        """Separated spans have no overlap."""
        assert compute_span_iou(0, 5, 10, 15) == 0.0

    def test_zero_length_span(self):
        """Zero-length spans should return 0.0."""
        assert compute_span_iou(5, 5, 0, 10) == 0.0


class TestComputeTermPrecision:
    """Tests for per-term precision computation."""

    def test_all_true_positives(self):
        """When all predictions match gold, precision is 1.0."""
        predictions = [
            {"note_id": "1", "start": 0, "end": 10, "text": "diabetes"},
            {"note_id": "1", "start": 20, "end": 30, "text": "diabetes"},
        ]
        gold = [
            {"note_id": "1", "start": 0, "end": 10},
            {"note_id": "1", "start": 20, "end": 30},
        ]
        stats = compute_term_precision(predictions, gold)
        assert stats["diabetes"]["tp"] == 2
        assert stats["diabetes"]["fp"] == 0
        assert stats["diabetes"]["precision"] == 1.0

    def test_all_false_positives(self):
        """When no predictions match gold, precision is 0.0."""
        predictions = [
            {"note_id": "1", "start": 0, "end": 10, "text": "noisy"},
            {"note_id": "1", "start": 20, "end": 30, "text": "noisy"},
        ]
        gold = [
            {"note_id": "1", "start": 100, "end": 110},  # No overlap
        ]
        stats = compute_term_precision(predictions, gold)
        assert stats["noisy"]["tp"] == 0
        assert stats["noisy"]["fp"] == 2
        assert stats["noisy"]["precision"] == 0.0

    def test_mixed_precision(self):
        """Mixed TP and FP."""
        predictions = [
            {"note_id": "1", "start": 0, "end": 10, "text": "fever"},  # TP
            {"note_id": "1", "start": 100, "end": 110, "text": "fever"},  # FP
        ]
        gold = [
            {"note_id": "1", "start": 0, "end": 10},
        ]
        stats = compute_term_precision(predictions, gold)
        assert stats["fever"]["tp"] == 1
        assert stats["fever"]["fp"] == 1
        assert stats["fever"]["precision"] == 0.5

    def test_handles_mention_key(self):
        """Should work with 'mention' key instead of 'text'."""
        predictions = [
            {"note_id": "1", "start": 0, "end": 10, "mention": "cough"},
        ]
        gold = [
            {"note_id": "1", "start": 0, "end": 10},
        ]
        stats = compute_term_precision(predictions, gold)
        assert "cough" in stats
        assert stats["cough"]["tp"] == 1

    def test_empty_predictions(self):
        """Empty predictions returns empty dict."""
        stats = compute_term_precision([], [{"note_id": "1", "start": 0, "end": 10}])
        assert stats == {}

    def test_normalizes_term_case(self):
        """Terms should be normalized to lowercase."""
        predictions = [
            {"note_id": "1", "start": 0, "end": 10, "text": "HEADACHE"},
            {"note_id": "1", "start": 20, "end": 30, "text": "Headache"},
        ]
        gold = [
            {"note_id": "1", "start": 0, "end": 10},
            {"note_id": "1", "start": 20, "end": 30},
        ]
        stats = compute_term_precision(predictions, gold)
        assert "headache" in stats
        assert stats["headache"]["tp"] == 2

    def test_different_notes(self):
        """Predictions should only match gold in same note."""
        predictions = [
            {"note_id": "1", "start": 0, "end": 10, "text": "pain"},
        ]
        gold = [
            {"note_id": "2", "start": 0, "end": 10},  # Different note
        ]
        stats = compute_term_precision(predictions, gold)
        assert stats["pain"]["tp"] == 0
        assert stats["pain"]["fp"] == 1


class TestGenerateBlacklist:
    """Tests for blacklist generation."""

    def test_blacklists_low_precision_terms(self):
        """Terms with precision below threshold are blacklisted."""
        # 5 predictions, none matching gold
        predictions = [
            {"note_id": "1", "start": i * 10, "end": i * 10 + 5, "text": "noise"}
            for i in range(5)
        ]
        gold = []  # No gold = 0% precision

        blacklist = generate_blacklist(
            predictions, gold, precision_threshold=0.5, min_occurrences=5
        )
        assert "noise" in blacklist

    def test_respects_min_occurrences(self):
        """Terms below min_occurrences are not blacklisted."""
        # Only 3 predictions (below min_occurrences=5)
        predictions = [
            {"note_id": "1", "start": i * 10, "end": i * 10 + 5, "text": "rare"}
            for i in range(3)
        ]
        gold = []

        blacklist = generate_blacklist(
            predictions, gold, precision_threshold=0.5, min_occurrences=5
        )
        assert "rare" not in blacklist

    def test_keeps_high_precision_terms(self):
        """Terms with precision above threshold are not blacklisted."""
        predictions = [
            {"note_id": "1", "start": 0, "end": 10, "text": "accurate"},
            {"note_id": "1", "start": 20, "end": 30, "text": "accurate"},
            {"note_id": "1", "start": 40, "end": 50, "text": "accurate"},
            {"note_id": "1", "start": 60, "end": 70, "text": "accurate"},
            {"note_id": "1", "start": 80, "end": 90, "text": "accurate"},
        ]
        gold = [
            {"note_id": "1", "start": 0, "end": 10},
            {"note_id": "1", "start": 20, "end": 30},
            {"note_id": "1", "start": 40, "end": 50},
        ]
        # 3/5 = 60% precision > 50% threshold
        blacklist = generate_blacklist(
            predictions, gold, precision_threshold=0.5, min_occurrences=5
        )
        assert "accurate" not in blacklist

    def test_empty_predictions_returns_empty_blacklist(self):
        """Empty predictions returns empty blacklist."""
        blacklist = generate_blacklist([], [])
        assert blacklist == set()


class TestFilterByBlacklist:
    """Tests for filtering predictions with blacklist."""

    def test_removes_blacklisted_terms(self):
        """Blacklisted terms are removed."""
        predictions = [
            {"note_id": "1", "start": 0, "end": 5, "text": "good"},
            {"note_id": "1", "start": 10, "end": 15, "text": "bad"},
            {"note_id": "1", "start": 20, "end": 25, "text": "okay"},
        ]
        blacklist = {"bad"}

        kept, removed = filter_by_blacklist(predictions, blacklist)
        assert len(kept) == 2
        assert removed == 1
        assert all(p["text"] != "bad" for p in kept)

    def test_handles_case_insensitive(self):
        """Blacklist matching is case-insensitive."""
        predictions = [
            {"note_id": "1", "start": 0, "end": 5, "text": "BAD"},
            {"note_id": "1", "start": 10, "end": 15, "text": "Bad"},
        ]
        blacklist = {"bad"}

        kept, removed = filter_by_blacklist(predictions, blacklist)
        assert len(kept) == 0
        assert removed == 2

    def test_empty_blacklist_keeps_all(self):
        """Empty blacklist keeps all predictions."""
        predictions = [
            {"note_id": "1", "start": 0, "end": 5, "text": "anything"},
        ]
        kept, removed = filter_by_blacklist(predictions, set())
        assert len(kept) == 1
        assert removed == 0

    def test_empty_predictions(self):
        """Empty predictions returns empty list."""
        kept, removed = filter_by_blacklist([], {"bad"})
        assert kept == []
        assert removed == 0

    def test_handles_mention_key(self):
        """Works with 'mention' key."""
        predictions = [
            {"note_id": "1", "start": 0, "end": 5, "mention": "blocked"},
        ]
        blacklist = {"blocked"}

        kept, removed = filter_by_blacklist(predictions, blacklist)
        assert len(kept) == 0
        assert removed == 1


class TestLoadSaveBlacklist:
    """Tests for blacklist I/O."""

    def test_loads_list_format(self):
        """Loads blacklist from JSON list."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(["Term One", "TERM TWO", "  term three  "], f)
            path = f.name

        try:
            result = load_blacklist(path)
            assert result == {"term one", "term two", "term three"}
        finally:
            Path(path).unlink()

    def test_loads_dict_format(self):
        """Loads blacklist from JSON dict with 'blacklist' key."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump({"blacklist": ["Alpha", "Beta"]}, f)
            path = f.name

        try:
            result = load_blacklist(path)
            assert result == {"alpha", "beta"}
        finally:
            Path(path).unlink()

    def test_invalid_format_raises(self):
        """Invalid JSON format raises ValueError."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump({"wrong_key": ["a", "b"]}, f)
            path = f.name

        try:
            with pytest.raises(ValueError, match="Invalid blacklist format"):
                load_blacklist(path)
        finally:
            Path(path).unlink()

    def test_file_not_found(self):
        """Missing file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_blacklist("/nonexistent/path.json")

    def test_save_and_load_roundtrip(self):
        """Saved blacklist can be loaded back."""
        original = {"term1", "term2", "term3"}

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "blacklist.json"
            save_blacklist(original, path)
            loaded = load_blacklist(path)

        assert loaded == original

    def test_save_creates_parent_dirs(self):
        """save_blacklist creates parent directories."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "nested" / "dir" / "blacklist.json"
            save_blacklist({"test"}, path)
            assert path.exists()

    def test_save_produces_sorted_json(self):
        """Saved JSON is sorted for consistent output."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "blacklist.json"
            save_blacklist({"zebra", "apple", "mango"}, path)

            with open(path) as f:
                data = json.load(f)

            assert data == ["apple", "mango", "zebra"]
