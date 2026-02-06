#!/usr/bin/env python3
"""
Reusable utilities for evaluation metrics and HTML report generation.

This module is extracted from research/scripts/generate_eval_report.py so it can be
reused by the full pipeline, unit tests, and the standalone CLI.
"""
from __future__ import annotations

import html as html_lib
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp

logger = logging.getLogger(__name__)

# SNOMED CT description type ID for Fully Specified Name (FSN).
# FSN is the unambiguous, unique description for a concept in SNOMED CT.
# Reference: https://confluence.ihtsdotools.org/display/DOCGLOSS/Fully+Specified+Name
FSN_TYPE_ID: int = 900000000000003001


def load_concept_names(terms_path: str) -> Dict[str, str]:
    """
    Load concept ID -> human-readable name mapping from terms parquet.
    Uses FSN (Fully Specified Name) if available, otherwise first synonym.
    """
    try:
        df = pd.read_parquet(terms_path)
        df["concept_id"] = df["concept_id"].astype(str)

        fsn_df = df[df["desc_type_id"] == FSN_TYPE_ID].drop_duplicates(
            subset="concept_id"
        )
        fsn_map = dict(zip(fsn_df["concept_id"], fsn_df["term"]))

        syn_df = df[df["desc_type_id"] != FSN_TYPE_ID].drop_duplicates(
            subset="concept_id"
        )
        syn_map = dict(zip(syn_df["concept_id"], syn_df["term"]))

        concept_names = {**syn_map, **fsn_map}
        return concept_names
    except (FileNotFoundError, OSError) as e:
        logger.warning("Could not read terms file %s: %s", terms_path, e)
        return {}
    except (KeyError, ValueError) as e:
        logger.warning("Invalid terms file format %s: %s", terms_path, e)
        return {}


def get_concept_name(concept_id, concept_names: Dict[str, str], max_len: int = 50) -> str:
    if not concept_id or pd.isna(concept_id):
        return ""
    cid = str(concept_id)
    name = concept_names.get(cid, "")
    if name and len(name) > max_len:
        name = name[: max_len - 3] + "..."
    return name


def compute_iou_metrics(pred_df: pd.DataFrame, gt_df: pd.DataFrame) -> dict:
    """
    Compute character-level IoU metrics (macro average across concept IDs).
    """
    if pred_df.empty or gt_df.empty:
        return {"macro_iou": 0.0, "num_classes": 0}

    docs = np.unique(
        np.concatenate([pred_df.note_id.values, gt_df.note_id.values])
    )
    doc_index_mapping = dict(zip(docs, range(len(docs))))

    cats = np.unique(np.concatenate([pred_df.concept_id.values, gt_df.concept_id.values]))
    max_end = max(int(pred_df.end.max()), int(gt_df.end.max()))

    def populate_char_mtx(annot_df: pd.DataFrame):
        mtx = sp.lil_array((len(docs), max_end), dtype=np.uint64)
        for row in annot_df.itertuples():
            doc_idx = doc_index_mapping[row.note_id]
            mtx[doc_idx, row.start : row.end] = row.concept_id  # noqa: E203
        return mtx.tocsr()

    gt_mtx = populate_char_mtx(gt_df)
    pred_mtx = populate_char_mtx(pred_df)

    ious: List[float] = []
    for cat in cats:
        gt_cat = gt_mtx == cat
        pred_cat = pred_mtx == cat
        intersection = gt_cat.multiply(pred_cat)
        union = gt_cat + pred_cat
        union.data = np.ones_like(union.data)
        if union.sum() > 0:
            iou = intersection.sum() / union.sum()
            ious.append(float(iou))

    macro_iou = float(np.mean(ious)) if ious else 0.0
    return {
        "macro_iou": macro_iou,
        "num_classes": len(cats),
        "num_classes_with_iou": len(ious),
    }


def compute_span_metrics(pred_df: pd.DataFrame, gt_df: pd.DataFrame) -> dict:
    """Compute span-level precision, recall, F1 (mention detection only)."""
    pred_spans = set((r.note_id, int(r.start), int(r.end)) for r in pred_df.itertuples())
    gt_spans = set((r.note_id, int(r.start), int(r.end)) for r in gt_df.itertuples())

    tp = len(pred_spans & gt_spans)
    fp = len(pred_spans - gt_spans)
    fn = len(gt_spans - pred_spans)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    )

    return {
        "span_tp": tp,
        "span_fp": fp,
        "span_fn": fn,
        "span_precision": precision,
        "span_recall": recall,
        "span_f1": f1,
    }


def compute_linking_metrics(pred_df: pd.DataFrame, gt_df: pd.DataFrame) -> dict:
    """
    Linking metrics for spans that exactly match in position.
    """
    pred_concepts = {}
    for row in pred_df.itertuples():
        pred_concepts[(row.note_id, int(row.start), int(row.end))] = str(
            getattr(row, "concept_id", "")
        )

    gt_concepts = {}
    for row in gt_df.itertuples():
        gt_concepts[(row.note_id, int(row.start), int(row.end))] = str(
            getattr(row, "concept_id", "")
        )

    matching_spans = set(pred_concepts.keys()) & set(gt_concepts.keys())

    concept_correct = 0
    concept_wrong = 0
    for span in matching_spans:
        if pred_concepts[span] == gt_concepts[span]:
            concept_correct += 1
        else:
            concept_wrong += 1

    linking_accuracy = concept_correct / len(matching_spans) if matching_spans else 0.0
    return {
        "linking_correct": concept_correct,
        "linking_wrong": concept_wrong,
        "linking_total": len(matching_spans),
        "linking_accuracy": linking_accuracy,
    }


def compute_combined_metrics(pred_df: pd.DataFrame, gt_df: pd.DataFrame) -> dict:
    """
    Combined error categories:
    - tp_full: span AND concept correct
    - span_match_wrong_concept
    - fn_spans, fp_spans
    """
    pred_spans = {}
    for row in pred_df.itertuples():
        pred_spans[(row.note_id, int(row.start), int(row.end))] = str(
            getattr(row, "concept_id", "")
        )

    gt_spans = {}
    for row in gt_df.itertuples():
        gt_spans[(row.note_id, int(row.start), int(row.end))] = str(
            getattr(row, "concept_id", "")
        )

    pred_keys = set(pred_spans.keys())
    gt_keys = set(gt_spans.keys())

    matching_spans = pred_keys & gt_keys
    fn_spans = gt_keys - pred_keys
    fp_spans = pred_keys - gt_keys

    tp_full = 0
    span_match_wrong_concept = 0
    for span in matching_spans:
        if pred_spans[span] == gt_spans[span]:
            tp_full += 1
        else:
            span_match_wrong_concept += 1

    return {
        "tp_full": tp_full,
        "span_match_wrong_concept": span_match_wrong_concept,
        "fn_spans": len(fn_spans),
        "fp_spans": len(fp_spans),
        "total_gt": len(gt_keys),
        "total_pred": len(pred_keys),
    }


def compute_concept_metrics(pred_df: pd.DataFrame, gt_df: pd.DataFrame) -> dict:
    if "concept_id" not in pred_df.columns or "concept_id" not in gt_df.columns:
        return {}

    pred_concepts = set(pred_df["concept_id"].dropna().astype(str).unique())
    gt_concepts = set(gt_df["concept_id"].dropna().astype(str).unique())
    overlap = pred_concepts & gt_concepts

    return {
        "unique_pred_concepts": len(pred_concepts),
        "unique_gt_concepts": len(gt_concepts),
        "concept_overlap": len(overlap),
        "concept_coverage": len(overlap) / len(gt_concepts) if gt_concepts else 0.0,
    }


def extract_context_window(
    text: str, start: int, end: int, window_size: int = 100
) -> dict:
    if not text:
        return {
            "context_before": "",
            "mention": "",
            "mention_clean": "",
            "context_after": "",
            "full_context": "",
        }

    start = max(0, start)
    end = min(len(text), end)

    mention = text[start:end]
    ctx_start = max(0, start - window_size)
    context_before = text[ctx_start:start]
    if ctx_start > 0:
        context_before = "..." + context_before

    ctx_end = min(len(text), end + window_size)
    context_after = text[end:ctx_end]
    if ctx_end < len(text):
        context_after = context_after + "..."

    context_before = context_before.replace("\n", " ").replace("\r", " ")
    context_after = context_after.replace("\n", " ").replace("\r", " ")
    mention_clean = mention.replace("\n", " ").replace("\r", " ")

    return {
        "context_before": context_before,
        "mention": mention,
        "mention_clean": mention_clean,
        "context_after": context_after,
        "full_context": f"{context_before}[{mention_clean}]{context_after}",
    }


def get_error_examples(
    pred_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    notes_df: pd.DataFrame,
    n_examples: int = 20,
    context_window: int = 100,
    extended_context_window: int = 300,
    concept_names: Dict[str, str] | None = None,
) -> list:
    concept_names = concept_names or {}
    examples: List[dict] = []

    # Build a lazy lookup for note texts - only index notes_df, don't copy all text
    notes_df_indexed = notes_df.set_index("note_id")

    def get_note_text(note_id: str) -> str:
        """Lazily fetch note text only when needed."""
        try:
            return notes_df_indexed.loc[note_id, "text"]
        except KeyError:
            return ""

    pred_spans = {}
    for row in pred_df.itertuples():
        pred_spans[(row.note_id, int(row.start), int(row.end))] = str(
            getattr(row, "concept_id", "")
        )

    gt_spans = {}
    for row in gt_df.itertuples():
        gt_spans[(row.note_id, int(row.start), int(row.end))] = str(
            getattr(row, "concept_id", "")
        )

    matching_keys = set(pred_spans.keys()) & set(gt_spans.keys())
    fn_keys = set(gt_spans.keys()) - set(pred_spans.keys())
    fp_keys = set(pred_spans.keys()) - set(gt_spans.keys())

    n_per_category = max(1, n_examples // 4)

    wrong_concept_count = 0
    for key in matching_keys:
        if wrong_concept_count >= n_per_category:
            break
        note_id, start, end = key
        gt_cid = gt_spans[key]
        pred_cid = pred_spans[key]
        if gt_cid != pred_cid:
            text = get_note_text(note_id)
            compact_ctx = extract_context_window(text, start, end, context_window)
            extended_ctx = extract_context_window(
                text, start, end, extended_context_window
            )

            examples.append(
                {
                    "type": "Wrong Concept",
                    "note_id": note_id,
                    "start": start,
                    "end": end,
                    "mention": compact_ctx["mention_clean"][:100],
                    "context_before": compact_ctx["context_before"],
                    "context_after": compact_ctx["context_after"],
                    "extended_context_before": extended_ctx["context_before"],
                    "extended_context_after": extended_ctx["context_after"],
                    "gt_concept": gt_cid,
                    "gt_name": get_concept_name(gt_cid, concept_names, 60),
                    "pred_concept": pred_cid,
                    "pred_name": get_concept_name(pred_cid, concept_names, 60),
                }
            )
            wrong_concept_count += 1

    fn_count = 0
    for key in fn_keys:
        if fn_count >= n_per_category:
            break
        note_id, start, end = key
        gt_cid = gt_spans[key]
        text = get_note_text(note_id)
        compact_ctx = extract_context_window(text, start, end, context_window)
        extended_ctx = extract_context_window(text, start, end, extended_context_window)

        examples.append(
            {
                "type": "Missed Span",
                "note_id": note_id,
                "start": start,
                "end": end,
                "mention": compact_ctx["mention_clean"][:100],
                "context_before": compact_ctx["context_before"],
                "context_after": compact_ctx["context_after"],
                "extended_context_before": extended_ctx["context_before"],
                "extended_context_after": extended_ctx["context_after"],
                "gt_concept": gt_cid,
                "gt_name": get_concept_name(gt_cid, concept_names, 60),
                "pred_concept": "",
                "pred_name": "",
            }
        )
        fn_count += 1

    fp_count = 0
    for key in fp_keys:
        if fp_count >= n_per_category:
            break
        note_id, start, end = key
        pred_cid = pred_spans[key]
        text = get_note_text(note_id)
        compact_ctx = extract_context_window(text, start, end, context_window)
        extended_ctx = extract_context_window(text, start, end, extended_context_window)

        examples.append(
            {
                "type": "Extra Prediction",
                "note_id": note_id,
                "start": start,
                "end": end,
                "mention": compact_ctx["mention_clean"][:100],
                "context_before": compact_ctx["context_before"],
                "context_after": compact_ctx["context_after"],
                "extended_context_before": extended_ctx["context_before"],
                "extended_context_after": extended_ctx["context_after"],
                "gt_concept": "",
                "gt_name": "",
                "pred_concept": pred_cid,
                "pred_name": get_concept_name(pred_cid, concept_names, 60),
            }
        )
        fp_count += 1

    return examples


def generate_document_view(
    note_id: str,
    text: str,
    pred_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    concept_names: Dict[str, str] | None = None,
) -> dict:
    concept_names = concept_names or {}

    note_preds = pred_df[pred_df["note_id"] == note_id]
    note_gt = gt_df[gt_df["note_id"] == note_id]

    pred_spans = {}
    for row in note_preds.itertuples():
        pred_spans[(int(row.start), int(row.end))] = str(
            getattr(row, "concept_id", "")
        )

    gt_spans = {}
    for row in note_gt.itertuples():
        gt_spans[(int(row.start), int(row.end))] = str(
            getattr(row, "concept_id", "")
        )

    pred_keys = set(pred_spans.keys())
    gt_keys = set(gt_spans.keys())

    matching_span_keys = pred_keys & gt_keys
    fn_keys = gt_keys - pred_keys
    fp_keys = pred_keys - gt_keys

    all_spans: List[dict] = []

    for s, e in matching_span_keys:
        gt_cid = gt_spans[(s, e)]
        pred_cid = pred_spans[(s, e)]
        gt_name = get_concept_name(gt_cid, concept_names, 40)
        pred_name = get_concept_name(pred_cid, concept_names, 40)
        span_type = "tp" if gt_cid == pred_cid else "wrong_concept"
        all_spans.append(
            {
                "start": s,
                "end": e,
                "type": span_type,
                "gt_concept": gt_cid,
                "pred_concept": pred_cid,
                "gt_name": gt_name,
                "pred_name": pred_name,
            }
        )

    for s, e in fn_keys:
        gt_cid = gt_spans[(s, e)]
        gt_name = get_concept_name(gt_cid, concept_names, 40)
        all_spans.append(
            {
                "start": s,
                "end": e,
                "type": "fn",
                "gt_concept": gt_cid,
                "pred_concept": "",
                "gt_name": gt_name,
                "pred_name": "",
            }
        )

    for s, e in fp_keys:
        pred_cid = pred_spans[(s, e)]
        pred_name = get_concept_name(pred_cid, concept_names, 40)
        all_spans.append(
            {
                "start": s,
                "end": e,
                "type": "fp",
                "gt_concept": "",
                "pred_concept": pred_cid,
                "gt_name": "",
                "pred_name": pred_name,
            }
        )

    all_spans_sorted = sorted(all_spans, key=lambda x: (x["start"], -x["end"]))

    result_parts: List[str] = []
    last_end = 0
    counts = {"tp": 0, "wrong_concept": 0, "fn": 0, "fp": 0}

    for span in all_spans_sorted:
        s, e = span["start"], span["end"]
        if s < last_end:
            continue
        if s > last_end:
            result_parts.append(html_lib.escape(text[last_end:s]))

        mention = text[s:e]
        mention_escaped = html_lib.escape(mention)
        span_type = span["type"]
        counts[span_type] += 1

        if span_type == "tp":
            tooltip = f"CORRECT | {span['gt_concept']}: {span['gt_name']}"
            css_class = "span-tp"
        elif span_type == "wrong_concept":
            tooltip = (
                f"WRONG CONCEPT | GT: {span['gt_concept']} ({span['gt_name']}) | "
                f"Pred: {span['pred_concept']} ({span['pred_name']})"
            )
            css_class = "span-wrong-concept"
        elif span_type == "fn":
            tooltip = f"MISSED | GT: {span['gt_concept']} ({span['gt_name']})"
            css_class = "span-fn"
        else:
            tooltip = f"EXTRA | Pred: {span['pred_concept']} ({span['pred_name']})"
            css_class = "span-fp"

        result_parts.append(
            f'<span class="{css_class}" title="{html_lib.escape(tooltip)}">{mention_escaped}</span>'
        )
        last_end = e

    if last_end < len(text):
        result_parts.append(html_lib.escape(text[last_end:]))

    return {
        "html": "".join(result_parts),
        "stats": {
            "tp": counts["tp"],
            "wrong_concept": counts["wrong_concept"],
            "fn": counts["fn"],
            "fp": counts["fp"],
            "total_gt": len(gt_keys),
            "total_pred": len(pred_keys),
        },
    }


def generate_html_report(
    pred_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    notes_df: pd.DataFrame,
    metrics: dict,
    output_path: Path,
    title: str = "SNOMED CT Entity Linking - Baseline Evaluation",
    context_window: int = 100,
    extended_context_window: int = 300,
    n_examples: int = 50,
    concept_names: Optional[Dict[str, str]] = None,
) -> Path:
    concept_names = concept_names or {}

    iou_metrics = compute_iou_metrics(pred_df, gt_df)
    span_metrics = compute_span_metrics(pred_df, gt_df)
    linking_metrics = compute_linking_metrics(pred_df, gt_df)
    combined_metrics = compute_combined_metrics(pred_df, gt_df)
    concept_metrics = compute_concept_metrics(pred_df, gt_df)
    error_examples = get_error_examples(
        pred_df,
        gt_df,
        notes_df,
        n_examples=n_examples,
        context_window=context_window,
        extended_context_window=extended_context_window,
        concept_names=concept_names,
    )

    all_metrics = {
        **(metrics or {}),
        **iou_metrics,
        **span_metrics,
        **linking_metrics,
        **combined_metrics,
        **concept_metrics,
    }

    pred_notes = pred_df["note_id"].nunique()
    gt_notes = gt_df["note_id"].nunique()

    # The HTML template is kept identical to the previous script version for consistency
    html = f"""<!DOCTYPE html>
<html lang=\"en\">
<head>
    <meta charset=\"UTF-8\">
    <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\">
    <title>{title}</title>
    <style>
        * {{ box-sizing: border-box; }}
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; line-height: 1.6; color: #333; max-width: 1000px; margin: 0 auto; padding: 20px; background: #fff; }}
        h1 {{ color: #222; border-bottom: 2px solid #333; padding-bottom: 10px; }}
        h2 {{ color: #444; margin-top: 30px; }}
        .card {{ border: 1px solid #ddd; padding: 20px; margin: 20px 0; }}
        .metrics-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 15px; }}
        .metric-box {{ border: 1px solid #ccc; padding: 15px; text-align: center; }}
        .metric-box.primary {{ border: 2px solid #333; background: #f9f9f9; }}
        .metric-value {{ font-size: 1.8em; font-weight: bold; color: #222; }}
        .metric-label {{ font-size: 0.85em; color: #666; }}
        table {{ width: 100%; border-collapse: collapse; margin: 15px 0; font-size: 0.9em; }}
        th, td {{ padding: 10px; text-align: left; border: 1px solid #ddd; }}
        th {{ background: #f5f5f5; font-weight: 600; }}
        .error-fn {{ background: #fff0f0; }}
        .error-fp {{ background: #f5f5f5; }}
        .error-wrong-concept {{ background: #fffbf0; }}
        .tag {{ display: inline-block; padding: 2px 6px; font-size: 0.75em; font-weight: bold; }}
        .tag-fn {{ background: #d9534f; color: white; }}
        .tag-fp {{ background: #f0ad4e; color: white; }}
        .summary {{ display: flex; gap: 20px; flex-wrap: wrap; margin: 10px 0; }}
        .doc-viewer {{ border: 1px solid #ddd; margin: 10px 0; }}
        .doc-header {{ background: #f8f8f8; padding: 10px; display: flex; justify-content: space-between; cursor: pointer; }}
        .doc-content {{ display: none; padding: 10px; white-space: pre-wrap; }}
        .doc-content.show {{ display: block; }}
        .span-tp {{ background: #d4edda; border-bottom: 2px solid #28a745; }}
        .span-wrong-concept {{ background: #fff3cd; border-bottom: 2px solid #ffc107; }}
        .span-fn {{ background: #f8d7da; border-bottom: 2px solid #dc3545; }}
        .span-fp {{ background: #e2e3e5; border-bottom: 2px solid #6c757d; }}
        .legend {{ display: flex; gap: 10px; align-items: center; margin: 10px 0; }}
        .legend-item {{ display: flex; align-items: center; gap: 6px; }}
        .legend-color {{ width: 16px; height: 12px; display: inline-block; }}
        .legend-color.tp {{ background: #d4edda; border-bottom: 2px solid #28a745; }}
        .legend-color.wrong-concept {{ background: #fff3cd; border-bottom: 2px solid #ffc107; }}
        .legend-color.fn {{ background: #f8d7da; border-bottom: 2px solid #dc3545; }}
        .legend-color.fp {{ background: #e2e3e5; border-bottom: 2px solid #6c757d; }}
    </style>
</head>
<body>
    <h1>{title}</h1>
    <p class=\"timestamp\">Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>

    <div class=\"summary\">
        <div><strong>Predictions:</strong> <span>{len(pred_df):,}</span></div>
        <div><strong>Ground Truth:</strong> <span>{len(gt_df):,}</span></div>
        <div><strong>Notes:</strong> <span>{pred_notes}</span></div>
    </div>

    <div class=\"card\">
        <h2>Overall Performance</h2>
        <div class=\"metrics-grid\">
            <div class=\"metric-box primary\">
                <div class=\"metric-value\">{all_metrics.get('macro_iou', 0):.4f}</div>
                <div class=\"metric-label\">Macro IoU</div>
            </div>
            <div class=\"metric-box\">
                <div class=\"metric-value\">{all_metrics.get('tp_full', 0):,}</div>
                <div class=\"metric-label\">Fully Correct (span + concept)</div>
            </div>
            <div class=\"metric-box\">
                <div class=\"metric-value\">{all_metrics.get('span_match_wrong_concept', 0):,}</div>
                <div class=\"metric-label\">Wrong Concept</div>
            </div>
            <div class=\"metric-box\">
                <div class=\"metric-value\">{all_metrics.get('fn_spans', 0):,}</div>
                <div class=\"metric-label\">Missed Spans</div>
            </div>
        </div>
    </div>

    <div class=\"card\">
        <h2>Stage 1: Mention Detection</h2>
        <div class=\"metrics-grid\">
            <div class=\"metric-box\"><div class=\"metric-value\">{all_metrics.get('span_precision', 0):.1%}</div><div class=\"metric-label\">Precision</div></div>
            <div class=\"metric-box\"><div class=\"metric-value\">{all_metrics.get('span_recall', 0):.1%}</div><div class=\"metric-label\">Recall</div></div>
            <div class=\"metric-box\"><div class=\"metric-value\">{all_metrics.get('span_f1', 0):.1%}</div><div class=\"metric-label\">F1 Score</div></div>
        </div>
        <table>
            <tr><th>Category</th><th>Count</th><th>Description</th></tr>
            <tr><td>Span TP</td><td>{all_metrics.get('span_tp', 0):,}</td><td>Predicted span matches GT (position only)</td></tr>
            <tr><td>Span FP</td><td>{all_metrics.get('span_fp', 0):,}</td><td>Predicted span not in GT</td></tr>
            <tr><td>Span FN</td><td>{all_metrics.get('span_fn', 0):,}</td><td>GT span not predicted</td></tr>
        </table>
    </div>

    <div class=\"card\">
        <h2>Stage 2: Concept Linking</h2>
        <div class=\"metrics-grid\">
            <div class=\"metric-box\" style=\"border-color: #28a745;\"><div class=\"metric-value\" style=\"color: #28a745;\">{all_metrics.get('linking_accuracy', 0):.1%}</div><div class=\"metric-label\">Linking Accuracy</div></div>
            <div class=\"metric-box\"><div class=\"metric-value\">{all_metrics.get('linking_correct', 0):,}</div><div class=\"metric-label\">Correct Concept</div></div>
            <div class=\"metric-box\"><div class=\"metric-value\">{all_metrics.get('linking_wrong', 0):,}</div><div class=\"metric-label\">Wrong Concept</div></div>
        </div>
        <table>
            <tr><th>Category</th><th>Count</th><th>Description</th></tr>
            <tr style=\"background: #d4edda;\"><td>Correct</td><td>{all_metrics.get('linking_correct', 0):,}</td><td>Span matched AND concept ID matched</td></tr>
            <tr style=\"background: #fff3cd;\"><td>Wrong Concept</td><td>{all_metrics.get('linking_wrong', 0):,}</td><td>Span matched BUT concept ID wrong</td></tr>
        </table>
    </div>

    <div class=\"card\">
        <h2>Document Viewer</h2>
        <div class=\"legend\">
            <div class=\"legend-item\"><div class=\"legend-color tp\"></div> Correct (span + concept)</div>
            <div class=\"legend-item\"><div class=\"legend-color wrong-concept\"></div> Wrong Concept</div>
            <div class=\"legend-item\"><div class=\"legend-color fn\"></div> Missed</div>
            <div class=\"legend-item\"><div class=\"legend-color fp\"></div> Extra</div>
        </div>
"""

    note_texts = dict(zip(notes_df["note_id"], notes_df["text"]))
    note_ids = sorted(pred_df["note_id"].unique())
    for doc_idx, note_id in enumerate(note_ids):
        text = note_texts.get(note_id, "")
        if not text:
            continue
        doc_view = generate_document_view(note_id, text, pred_df, gt_df, concept_names)
        stats = doc_view["stats"]
        html += f"""        <div class=\"doc-viewer\">
            <div class=\"doc-header\" data-doc=\"{doc_idx}\">
                <div>
                    <span class=\"doc-expand-icon\">&#9654;</span>
                    <span class=\"doc-title\">{note_id}</span>
                </div>
                <div class=\"doc-stats\">
                    <span class=\"stat-tp\" title=\"Correct (span + concept)\">{stats['tp']}</span>
                    <span style=\"color: #ffc107;\" title=\"Wrong concept\">{stats['wrong_concept']}</span>
                    <span class=\"stat-fn\" title=\"Missed spans\">{stats['fn']}</span>
                    <span class=\"stat-fp\" title=\"Extra predictions\">{stats['fp']}</span>
                </div>
            </div>
            <div class=\"doc-content\" data-doc-content=\"{doc_idx}\">{doc_view['html']}</div>
        </div>
"""

    html += """    </div>

    <div class=\"card\">
        <h2>Error Analysis (Sample)</h2>
        <table id=\"error-table\">
            <tr><th style=\"width: 30px;\"></th><th>Type</th><th>Context</th><th>Concepts</th></tr>
"""

    examples = error_examples
    for idx, ex in enumerate(examples):
        error_type = ex["type"]
        if error_type == "Wrong Concept":
            error_class = "error-wrong-concept"
            tag_text = "WRONG"
            tag_style = "background: #ffc107; color: #000;"
        elif error_type == "Missed Span":
            error_class = "error-fn"
            tag_text = "MISSED"
            tag_style = "background: #dc3545; color: white;"
        else:
            error_class = "error-fp"
            tag_text = "EXTRA"
            tag_style = "background: #6c757d; color: white;"

        ctx_before = html_lib.escape(ex.get("context_before", ""))
        ctx_after = html_lib.escape(ex.get("context_after", ""))
        mention = html_lib.escape(ex.get("mention", ""))
        ext_ctx_before = html_lib.escape(ex.get("extended_context_before", ""))
        ext_ctx_after = html_lib.escape(ex.get("extended_context_after", ""))

        gt_concept = ex.get("gt_concept", "")
        gt_name = ex.get("gt_name", "")
        pred_concept = ex.get("pred_concept", "")
        pred_name = ex.get("pred_name", "")

        if gt_concept and pred_concept:
            concept_html = f"""<div style=\"font-size: 0.85em;\">
                <div style=\"color: #28a745;\"><strong>GT:</strong> {html_lib.escape(gt_name)}</div>
                <div style=\"color: #888; font-size: 0.9em;\">{gt_concept}</div>
                <div style=\"color: #dc3545; margin-top: 5px;\"><strong>Pred:</strong> {html_lib.escape(pred_name)}</div>
                <div style=\"color: #888; font-size: 0.9em;\">{pred_concept}</div>
            </div>"""
        elif gt_concept:
            concept_html = f"""<div style=\"font-size: 0.85em;\">
                <div><strong>GT:</strong> {html_lib.escape(gt_name)}</div>
                <div style=\"color: #888; font-size: 0.9em;\">{gt_concept}</div>
            </div>"""
        else:
            concept_html = f"""<div style=\"font-size: 0.85em;\">
                <div><strong>Pred:</strong> {html_lib.escape(pred_name)}</div>
                <div style=\"color: #888; font-size: 0.9em;\">{pred_concept}</div>
            </div>"""

        html += f"""            <tr class=\"{error_class} error-row\" data-row=\"{idx}\">
                <td><span class=\"expand-icon\">&#9654;</span></td>
                <td><span class=\"tag\" style=\"{tag_style}\">{tag_text}</span><br><small>{ex['note_id'][:12]}...</small></td>
                <td class=\"context-cell\"><span class=\"context-before\">{ctx_before}</span><span class=\"mention-highlight\">{mention}</span><span class=\"context-after\">{ctx_after}</span></td>
                <td>{concept_html}</td>
            </tr>
            <tr class=\"expanded-row\" data-expanded=\"{idx}\">
                <td colspan=\"4\">
                    <div class=\"expanded-content\">
                        <div class=\"context-label\">Extended Context:</div>
                        <span class=\"context-before\">{ext_ctx_before}</span><span class=\"mention-highlight\">{mention}</span><span class=\"context-after\">{ext_ctx_after}</span>
                        <div class=\"context-info\">Note: {ex['note_id']} | Span: [{ex['start']}-{ex['end']}]</div>
                    </div>
                </td>
            </tr>
"""

    html += """
        </table>
    </div>

    <script>
        document.querySelectorAll('.error-row').forEach(row => {
            row.addEventListener('click', () => {
                const rowId = row.dataset.row;
                const expandedRow = document.querySelector(`[data-expanded="${rowId}"]`);
                row.classList.toggle('active');
                expandedRow.classList.toggle('show');
            });
        });
        document.querySelectorAll('.doc-header').forEach(header => {
            header.addEventListener('click', () => {
                const docId = header.dataset.doc;
                const content = document.querySelector(`[data-doc-content="${docId}"]`);
                header.classList.toggle('active');
                content.classList.toggle('show');
            });
        });
    </script>

</body>
</html>
"""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        f.write(html)
    return output_path

