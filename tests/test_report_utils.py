import tempfile
from pathlib import Path

import pandas as pd

from research.scripts.evaluation import report_utils as ru


def _df(rows):
    return pd.DataFrame(rows)


# =============================================================================
# Span Metrics Tests
# =============================================================================


def test_compute_span_metrics_simple():
    pred = _df([
        {"note_id": "n1", "start": 0, "end": 4, "concept_id": "A"},
        {"note_id": "n1", "start": 10, "end": 12, "concept_id": "B"},
    ])
    gt = _df([
        {"note_id": "n1", "start": 0, "end": 4, "concept_id": "A"},
        {"note_id": "n1", "start": 5, "end": 8, "concept_id": "C"},
    ])
    m = ru.compute_span_metrics(pred, gt)
    assert m["span_tp"] == 1
    assert m["span_fp"] == 1
    assert m["span_fn"] == 1
    assert 0 < m["span_precision"] < 1
    assert 0 < m["span_recall"] < 1


def test_compute_span_metrics_empty_dataframes():
    pred = _df([])
    gt = _df([])
    # Add required columns to empty dataframes
    pred = pd.DataFrame(columns=["note_id", "start", "end", "concept_id"])
    gt = pd.DataFrame(columns=["note_id", "start", "end", "concept_id"])
    m = ru.compute_span_metrics(pred, gt)
    assert m["span_tp"] == 0
    assert m["span_fp"] == 0
    assert m["span_fn"] == 0
    assert m["span_precision"] == 0.0
    assert m["span_recall"] == 0.0
    assert m["span_f1"] == 0.0


def test_compute_span_metrics_perfect_match():
    pred = _df([
        {"note_id": "n1", "start": 0, "end": 4, "concept_id": "A"},
        {"note_id": "n1", "start": 10, "end": 12, "concept_id": "B"},
    ])
    gt = _df([
        {"note_id": "n1", "start": 0, "end": 4, "concept_id": "A"},
        {"note_id": "n1", "start": 10, "end": 12, "concept_id": "B"},
    ])
    m = ru.compute_span_metrics(pred, gt)
    assert m["span_tp"] == 2
    assert m["span_fp"] == 0
    assert m["span_fn"] == 0
    assert m["span_precision"] == 1.0
    assert m["span_recall"] == 1.0
    assert m["span_f1"] == 1.0


# =============================================================================
# Linking Metrics Tests
# =============================================================================


def test_compute_linking_metrics_exact_match():
    pred = _df([
        {"note_id": "n1", "start": 0, "end": 4, "concept_id": "A"},
        {"note_id": "n1", "start": 10, "end": 12, "concept_id": "B"},
    ])
    gt = _df([
        {"note_id": "n1", "start": 0, "end": 4, "concept_id": "A"},
        {"note_id": "n1", "start": 10, "end": 12, "concept_id": "C"},
    ])
    m = ru.compute_linking_metrics(pred, gt)
    assert m["linking_total"] == 2
    assert m["linking_correct"] == 1
    assert m["linking_wrong"] == 1
    assert 0 < m["linking_accuracy"] < 1


def test_compute_linking_metrics_no_matching_spans():
    pred = _df([
        {"note_id": "n1", "start": 0, "end": 4, "concept_id": "A"},
    ])
    gt = _df([
        {"note_id": "n1", "start": 10, "end": 14, "concept_id": "B"},
    ])
    m = ru.compute_linking_metrics(pred, gt)
    assert m["linking_total"] == 0
    assert m["linking_correct"] == 0
    assert m["linking_wrong"] == 0
    assert m["linking_accuracy"] == 0.0


def test_compute_linking_metrics_all_correct():
    pred = _df([
        {"note_id": "n1", "start": 0, "end": 4, "concept_id": "A"},
        {"note_id": "n1", "start": 10, "end": 12, "concept_id": "B"},
    ])
    gt = _df([
        {"note_id": "n1", "start": 0, "end": 4, "concept_id": "A"},
        {"note_id": "n1", "start": 10, "end": 12, "concept_id": "B"},
    ])
    m = ru.compute_linking_metrics(pred, gt)
    assert m["linking_accuracy"] == 1.0


# =============================================================================
# Combined Metrics Tests
# =============================================================================


def test_compute_combined_metrics_buckets():
    pred = _df([
        {"note_id": "n1", "start": 0, "end": 4, "concept_id": "A"},
        {"note_id": "n1", "start": 10, "end": 12, "concept_id": "B"},
        {"note_id": "n1", "start": 20, "end": 22, "concept_id": "D"},
    ])
    gt = _df([
        {"note_id": "n1", "start": 0, "end": 4, "concept_id": "A"},
        {"note_id": "n1", "start": 10, "end": 12, "concept_id": "C"},
        {"note_id": "n1", "start": 30, "end": 32, "concept_id": "E"},
    ])
    m = ru.compute_combined_metrics(pred, gt)
    assert m["tp_full"] == 1
    assert m["span_match_wrong_concept"] == 1
    assert m["fp_spans"] == 1
    assert m["fn_spans"] == 1


def test_compute_combined_metrics_empty():
    pred = pd.DataFrame(columns=["note_id", "start", "end", "concept_id"])
    gt = pd.DataFrame(columns=["note_id", "start", "end", "concept_id"])
    m = ru.compute_combined_metrics(pred, gt)
    assert m["tp_full"] == 0
    assert m["span_match_wrong_concept"] == 0
    assert m["fp_spans"] == 0
    assert m["fn_spans"] == 0


# =============================================================================
# IoU Metrics Tests
# =============================================================================


def test_compute_iou_metrics_perfect_match():
    pred = _df([
        {"note_id": "n1", "start": 0, "end": 10, "concept_id": 123},
    ])
    gt = _df([
        {"note_id": "n1", "start": 0, "end": 10, "concept_id": 123},
    ])
    m = ru.compute_iou_metrics(pred, gt)
    assert m["macro_iou"] == 1.0
    assert m["num_classes"] == 1


def test_compute_iou_metrics_no_overlap():
    pred = _df([
        {"note_id": "n1", "start": 0, "end": 10, "concept_id": 123},
    ])
    gt = _df([
        {"note_id": "n1", "start": 20, "end": 30, "concept_id": 456},
    ])
    m = ru.compute_iou_metrics(pred, gt)
    assert m["macro_iou"] == 0.0
    assert m["num_classes"] == 2


def test_compute_iou_metrics_empty():
    pred = pd.DataFrame(columns=["note_id", "start", "end", "concept_id"])
    gt = pd.DataFrame(columns=["note_id", "start", "end", "concept_id"])
    m = ru.compute_iou_metrics(pred, gt)
    assert m["macro_iou"] == 0.0
    assert m["num_classes"] == 0


def test_compute_iou_metrics_partial_overlap():
    # Pred covers chars 0-10, GT covers chars 5-15, both with same concept
    # Intersection: 5-10 (5 chars), Union: 0-15 (15 chars), IoU = 5/15 = 0.333
    pred = _df([
        {"note_id": "n1", "start": 0, "end": 10, "concept_id": 123},
    ])
    gt = _df([
        {"note_id": "n1", "start": 5, "end": 15, "concept_id": 123},
    ])
    m = ru.compute_iou_metrics(pred, gt)
    assert 0.3 < m["macro_iou"] < 0.4  # ~0.333


# =============================================================================
# Concept Metrics Tests
# =============================================================================


def test_compute_concept_metrics_overlap():
    pred = _df([
        {"note_id": "n1", "start": 0, "end": 4, "concept_id": "A"},
        {"note_id": "n1", "start": 10, "end": 12, "concept_id": "B"},
        {"note_id": "n1", "start": 20, "end": 22, "concept_id": "C"},
    ])
    gt = _df([
        {"note_id": "n1", "start": 0, "end": 4, "concept_id": "A"},
        {"note_id": "n1", "start": 10, "end": 12, "concept_id": "B"},
        {"note_id": "n1", "start": 30, "end": 32, "concept_id": "D"},
    ])
    m = ru.compute_concept_metrics(pred, gt)
    assert m["unique_pred_concepts"] == 3
    assert m["unique_gt_concepts"] == 3
    assert m["concept_overlap"] == 2  # A and B
    assert m["concept_coverage"] == 2 / 3


def test_compute_concept_metrics_no_overlap():
    pred = _df([
        {"note_id": "n1", "start": 0, "end": 4, "concept_id": "A"},
    ])
    gt = _df([
        {"note_id": "n1", "start": 10, "end": 14, "concept_id": "B"},
    ])
    m = ru.compute_concept_metrics(pred, gt)
    assert m["concept_overlap"] == 0
    assert m["concept_coverage"] == 0.0


def test_compute_concept_metrics_missing_column():
    pred = _df([{"note_id": "n1", "start": 0, "end": 4}])
    gt = _df([{"note_id": "n1", "start": 0, "end": 4, "concept_id": "A"}])
    m = ru.compute_concept_metrics(pred, gt)
    assert m == {}


# =============================================================================
# Context Window Tests
# =============================================================================


def test_extract_context_window_basic():
    text = "The patient has hypertension and diabetes."
    # "hypertension" starts at 16, ends at 28
    ctx = ru.extract_context_window(text, 16, 28, window_size=10)
    assert ctx["mention"] == "hypertension"
    assert ctx["mention_clean"] == "hypertension"
    # Context may include ellipsis prefix when truncated
    assert "tient has " in ctx["context_before"]
    assert " and diabe" in ctx["context_after"]


def test_extract_context_window_empty_text():
    ctx = ru.extract_context_window("", 0, 10, window_size=10)
    assert ctx["mention"] == ""
    assert ctx["context_before"] == ""
    assert ctx["context_after"] == ""


def test_extract_context_window_at_start():
    text = "Hypertension is a condition."
    ctx = ru.extract_context_window(text, 0, 12, window_size=10)
    assert ctx["mention"] == "Hypertension"
    assert ctx["context_before"] == ""  # No text before
    assert " is a cond" in ctx["context_after"]


def test_extract_context_window_at_end():
    text = "The patient has hypertension"
    ctx = ru.extract_context_window(text, 16, 28, window_size=10)
    assert ctx["mention"] == "hypertension"
    assert ctx["context_after"] == ""  # No text after


def test_extract_context_window_with_newlines():
    text = "Line 1\nLine 2\nLine 3"
    ctx = ru.extract_context_window(text, 7, 13, window_size=5)
    assert ctx["mention_clean"] == "Line 2"
    # Newlines should be replaced with spaces in context
    assert "\n" not in ctx["context_before"]
    assert "\n" not in ctx["context_after"]


def test_extract_context_window_unicode():
    text = "El paciente tiene hipertensión arterial."
    ctx = ru.extract_context_window(text, 18, 30, window_size=10)
    assert ctx["mention"] == "hipertensión"


# =============================================================================
# Error Examples Tests
# =============================================================================


def test_get_error_examples_basic():
    pred = _df([
        {"note_id": "n1", "start": 0, "end": 4, "concept_id": "A"},
        {"note_id": "n1", "start": 10, "end": 14, "concept_id": "B"},  # Wrong concept
        {"note_id": "n1", "start": 20, "end": 24, "concept_id": "D"},  # Extra
    ])
    gt = _df([
        {"note_id": "n1", "start": 0, "end": 4, "concept_id": "A"},
        {"note_id": "n1", "start": 10, "end": 14, "concept_id": "C"},  # Wrong concept
        {"note_id": "n1", "start": 30, "end": 34, "concept_id": "E"},  # Missed
    ])
    notes = _df([
        {"note_id": "n1", "text": "ABCD 12345 EFGH 12345 IJKL 12345 MNOP 12345"},
    ])
    examples = ru.get_error_examples(pred, gt, notes, n_examples=10)
    assert len(examples) > 0
    # Check that we have different error types
    types = {ex["type"] for ex in examples}
    assert "Wrong Concept" in types or "Missed Span" in types or "Extra Prediction" in types


def test_get_error_examples_empty():
    pred = pd.DataFrame(columns=["note_id", "start", "end", "concept_id"])
    gt = pd.DataFrame(columns=["note_id", "start", "end", "concept_id"])
    notes = _df([{"note_id": "n1", "text": "Some text here."}])
    examples = ru.get_error_examples(pred, gt, notes)
    assert examples == []


# =============================================================================
# Get Concept Name Tests
# =============================================================================


def test_get_concept_name_basic():
    concept_names = {"123": "Hypertension", "456": "Diabetes mellitus"}
    assert ru.get_concept_name("123", concept_names) == "Hypertension"
    assert ru.get_concept_name("456", concept_names) == "Diabetes mellitus"
    assert ru.get_concept_name("789", concept_names) == ""  # Not found


def test_get_concept_name_truncation():
    concept_names = {"123": "A very long concept name that exceeds the limit"}
    result = ru.get_concept_name("123", concept_names, max_len=20)
    assert len(result) == 20
    assert result.endswith("...")


def test_get_concept_name_none_or_nan():
    concept_names = {"123": "Test"}
    assert ru.get_concept_name(None, concept_names) == ""
    assert ru.get_concept_name(float("nan"), concept_names) == ""
    assert ru.get_concept_name("", concept_names) == ""


# =============================================================================
# Document View Tests
# =============================================================================


def test_generate_document_view_basic():
    pred = _df([
        {"note_id": "n1", "start": 0, "end": 4, "concept_id": "A"},
    ])
    gt = _df([
        {"note_id": "n1", "start": 0, "end": 4, "concept_id": "A"},
    ])
    result = ru.generate_document_view("n1", "ABCD EFGH", pred, gt)
    assert "html" in result
    assert "stats" in result
    assert result["stats"]["tp"] == 1
    assert "span-tp" in result["html"]


def test_generate_document_view_all_error_types():
    pred = _df([
        {"note_id": "n1", "start": 0, "end": 4, "concept_id": "A"},  # TP
        {"note_id": "n1", "start": 5, "end": 9, "concept_id": "B"},  # Wrong concept
        {"note_id": "n1", "start": 15, "end": 19, "concept_id": "D"},  # FP
    ])
    gt = _df([
        {"note_id": "n1", "start": 0, "end": 4, "concept_id": "A"},  # TP
        {"note_id": "n1", "start": 5, "end": 9, "concept_id": "C"},  # Wrong concept
        {"note_id": "n1", "start": 10, "end": 14, "concept_id": "E"},  # FN
    ])
    text = "ABCD EFGH IJKL MNOP QRST"
    result = ru.generate_document_view("n1", text, pred, gt)
    assert result["stats"]["tp"] == 1
    assert result["stats"]["wrong_concept"] == 1
    assert result["stats"]["fn"] == 1
    assert result["stats"]["fp"] == 1


# =============================================================================
# HTML Report Generation Tests
# =============================================================================


def test_generate_html_report_writes_file():
    pred = _df([
        {"note_id": "n1", "start": 0, "end": 4, "concept_id": 123456},
    ])
    gt = _df([
        {"note_id": "n1", "start": 0, "end": 4, "concept_id": 123456},
    ])
    notes = _df([
        {"note_id": "n1", "text": "ABCD EFGH IJK"},
    ])
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "report.html"
        rp = ru.generate_html_report(
            pred_df=pred,
            gt_df=gt,
            notes_df=notes,
            metrics={},
            output_path=out,
            title="Test Report",
        )
        assert rp.exists()
        text = rp.read_text()
        assert "Overall Performance" in text
        assert "Document Viewer" in text


def test_generate_html_report_with_concept_names():
    # Note: concept_id must be numeric for IoU computation (uses uint64 sparse matrix)
    pred = _df([
        {"note_id": "n1", "start": 0, "end": 4, "concept_id": 123},
    ])
    gt = _df([
        {"note_id": "n1", "start": 0, "end": 4, "concept_id": 123},
    ])
    notes = _df([
        {"note_id": "n1", "text": "ABCD EFGH IJK"},
    ])
    concept_names = {"123": "Hypertension"}
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "report.html"
        rp = ru.generate_html_report(
            pred_df=pred,
            gt_df=gt,
            notes_df=notes,
            metrics={},
            output_path=out,
            title="Test Report",
            concept_names=concept_names,
        )
        text = rp.read_text()
        assert "Hypertension" in text


def test_generate_html_report_escapes_html():
    """Test that special characters in text are properly escaped."""
    # Note: concept_id must be numeric for IoU computation (uses uint64 sparse matrix)
    pred = _df([
        {"note_id": "n1", "start": 0, "end": 12, "concept_id": 123},
    ])
    gt = _df([
        {"note_id": "n1", "start": 0, "end": 12, "concept_id": 123},
    ])
    notes = _df([
        {"note_id": "n1", "text": "<script>alert('XSS')</script> test"},
    ])
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "report.html"
        rp = ru.generate_html_report(
            pred_df=pred,
            gt_df=gt,
            notes_df=notes,
            metrics={},
            output_path=out,
            title="<script>XSS</script>",
        )
        text = rp.read_text()
        # The script tag in document text should be escaped
        assert "<script>alert" not in text
        # Check that it's properly escaped (either as HTML entities or removed)
        assert "&lt;script&gt;" in text or "alert('XSS')" not in text


def test_generate_html_report_multiple_documents():
    # Note: concept_id must be numeric for IoU computation (uses uint64 sparse matrix)
    pred = _df([
        {"note_id": "n1", "start": 0, "end": 4, "concept_id": 111},
        {"note_id": "n2", "start": 0, "end": 4, "concept_id": 222},
    ])
    gt = _df([
        {"note_id": "n1", "start": 0, "end": 4, "concept_id": 111},
        {"note_id": "n2", "start": 0, "end": 4, "concept_id": 222},
    ])
    notes = _df([
        {"note_id": "n1", "text": "ABCD test"},
        {"note_id": "n2", "text": "EFGH test"},
    ])
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "report.html"
        rp = ru.generate_html_report(
            pred_df=pred,
            gt_df=gt,
            notes_df=notes,
            metrics={},
            output_path=out,
            title="Multi-doc Report",
        )
        text = rp.read_text()
        # Should have document viewers for both notes
        assert "n1" in text
        assert "n2" in text


# =============================================================================
# FSN Type ID Constant Test
# =============================================================================


def test_fsn_type_id_constant_exists():
    """Test that the FSN_TYPE_ID constant is properly defined."""
    assert hasattr(ru, "FSN_TYPE_ID")
    assert ru.FSN_TYPE_ID == 900000000000003001
