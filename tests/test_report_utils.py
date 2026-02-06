import tempfile
from pathlib import Path

import pandas as pd

from research.scripts.evaluation import report_utils as ru


def _df(rows):
    return pd.DataFrame(rows)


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
