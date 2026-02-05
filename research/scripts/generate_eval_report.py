#!/usr/bin/env python3
"""
Generate HTML Evaluation Report for SNOMED CT Entity Linking

Reads evaluation results (metrics JSON, predictions CSV) and generates
an HTML report with metrics and error analysis.

Usage:
    python research/scripts/generate_eval_report.py \
        --predictions research/results/eval_test_predictions.csv \
        --ground-truth research/data/train_annotations.csv \
        --notes research/data/mimic-iv_notes_training_set.csv \
        --output research/results/baseline_eval_report.html
"""

import argparse
import html as html_lib
import json
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict
import pandas as pd
import numpy as np
import scipy.sparse as sp

# Prefer reusable utilities where available
try:
    from research.scripts.evaluation.report_utils import (
        load_concept_names as _load_concept_names,
        generate_html_report as _generate_html_report,
    )
except Exception:
    _load_concept_names = None
    _generate_html_report = None


def load_concept_names(terms_path: str) -> Dict[str, str]:
    """
    Load concept ID -> human-readable name mapping from terms parquet.
    Uses FSN (Fully Specified Name) if available, otherwise first synonym.
    """
    try:
        df = pd.read_parquet(terms_path)
        df['concept_id'] = df['concept_id'].astype(str)

        # FSN type ID
        FSN_TYPE = 900000000000003001

        # Get FSN for each concept (prefer FSN over synonyms)
        fsn_df = df[df['desc_type_id'] == FSN_TYPE].drop_duplicates(subset='concept_id')
        fsn_map = dict(zip(fsn_df['concept_id'], fsn_df['term']))

        # Get first synonym for concepts without FSN
        syn_df = df[df['desc_type_id'] != FSN_TYPE].drop_duplicates(subset='concept_id')
        syn_map = dict(zip(syn_df['concept_id'], syn_df['term']))

        # Merge: prefer FSN, fall back to synonym
        concept_names = {**syn_map, **fsn_map}
        return concept_names
    except Exception as e:
        print(f"Warning: Could not load concept names from {terms_path}: {e}")
        return {}


def get_concept_name(concept_id, concept_names: Dict[str, str], max_len: int = 50) -> str:
    """Get human-readable name for a concept ID."""
    if not concept_id or pd.isna(concept_id):
        return ""
    cid = str(concept_id)
    name = concept_names.get(cid, "")
    if name and len(name) > max_len:
        name = name[:max_len-3] + "..."
    return name


def compute_iou_metrics(pred_df: pd.DataFrame, gt_df: pd.DataFrame) -> dict:
    """
    Compute character-level IoU metrics (same as evaluation.py).
    Returns macro-averaged IoU and per-class IoUs.
    """
    if pred_df.empty or gt_df.empty:
        return {'macro_iou': 0.0, 'num_classes': 0}

    # Get mapping from note_id to index
    docs = np.unique(np.concatenate([
        pred_df.note_id.values,
        gt_df.note_id.values
    ]))
    doc_index_mapping = dict(zip(docs, range(len(docs))))

    # Union of concept IDs
    cats = np.unique(np.concatenate([
        pred_df.concept_id.values,
        gt_df.concept_id.values
    ]))

    # Max character index
    max_end = max(pred_df.end.max(), gt_df.end.max())

    def populate_char_mtx(annot_df):
        mtx = sp.lil_array((len(docs), max_end), dtype=np.uint64)
        for row in annot_df.itertuples():
            doc_idx = doc_index_mapping[row.note_id]
            mtx[doc_idx, row.start:row.end] = row.concept_id
        return mtx.tocsr()

    gt_mtx = populate_char_mtx(gt_df)
    pred_mtx = populate_char_mtx(pred_df)

    # IoU per concept class
    ious = []
    for cat in cats:
        gt_cat = gt_mtx == cat
        pred_cat = pred_mtx == cat
        intersection = gt_cat.multiply(pred_cat)
        union = gt_cat + pred_cat
        union.data = np.ones_like(union.data)  # binarize
        if union.sum() > 0:
            iou = intersection.sum() / union.sum()
            ious.append(float(iou))

    macro_iou = float(np.mean(ious)) if ious else 0.0

    return {
        'macro_iou': macro_iou,
        'num_classes': len(cats),
        'num_classes_with_iou': len(ious)
    }


def load_metrics_json(path: Path) -> dict:
    """Load metrics from JSON file if it exists."""
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {}


def compute_span_metrics(pred_df: pd.DataFrame, gt_df: pd.DataFrame) -> dict:
    """Compute span-level precision, recall, F1 (mention detection only, ignores concept)."""
    # Group by note_id
    pred_spans = set()
    for _, row in pred_df.iterrows():
        pred_spans.add((row['note_id'], row['start'], row['end']))

    gt_spans = set()
    for _, row in gt_df.iterrows():
        gt_spans.add((row['note_id'], row['start'], row['end']))

    tp = len(pred_spans & gt_spans)
    fp = len(pred_spans - gt_spans)
    fn = len(gt_spans - pred_spans)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    return {
        'span_tp': tp,
        'span_fp': fp,
        'span_fn': fn,
        'span_precision': precision,
        'span_recall': recall,
        'span_f1': f1
    }


def compute_linking_metrics(pred_df: pd.DataFrame, gt_df: pd.DataFrame) -> dict:
    """
    Compute concept linking metrics (only for spans that match).

    This measures: given a correctly detected span, how often is the concept correct?
    """
    # Build lookup: (note_id, start, end) -> concept_id
    pred_concepts = {}
    for _, row in pred_df.iterrows():
        key = (row['note_id'], int(row['start']), int(row['end']))
        pred_concepts[key] = str(row.get('concept_id', ''))

    gt_concepts = {}
    for _, row in gt_df.iterrows():
        key = (row['note_id'], int(row['start']), int(row['end']))
        gt_concepts[key] = str(row.get('concept_id', ''))

    # Find matching spans (TP for mention detection)
    matching_spans = set(pred_concepts.keys()) & set(gt_concepts.keys())

    # Count concept matches/mismatches
    concept_correct = 0
    concept_wrong = 0

    for span in matching_spans:
        if pred_concepts[span] == gt_concepts[span]:
            concept_correct += 1
        else:
            concept_wrong += 1

    linking_accuracy = concept_correct / len(matching_spans) if matching_spans else 0

    return {
        'linking_correct': concept_correct,
        'linking_wrong': concept_wrong,
        'linking_total': len(matching_spans),
        'linking_accuracy': linking_accuracy
    }


def compute_combined_metrics(pred_df: pd.DataFrame, gt_df: pd.DataFrame) -> dict:
    """
    Compute combined metrics showing all 4 error categories:
    1. TP (span match + concept match)
    2. Span match, wrong concept
    3. FN (missed span)
    4. FP (extra span)
    """
    # Build lookups
    pred_spans = {}
    for _, row in pred_df.iterrows():
        key = (row['note_id'], int(row['start']), int(row['end']))
        pred_spans[key] = str(row.get('concept_id', ''))

    gt_spans = {}
    for _, row in gt_df.iterrows():
        key = (row['note_id'], int(row['start']), int(row['end']))
        gt_spans[key] = str(row.get('concept_id', ''))

    pred_keys = set(pred_spans.keys())
    gt_keys = set(gt_spans.keys())

    # Span-level classification
    matching_spans = pred_keys & gt_keys
    fn_spans = gt_keys - pred_keys  # Missed
    fp_spans = pred_keys - gt_keys  # Extra

    # Concept-level classification (for matching spans)
    tp_full = 0  # Span + concept correct
    span_match_wrong_concept = 0

    for span in matching_spans:
        if pred_spans[span] == gt_spans[span]:
            tp_full += 1
        else:
            span_match_wrong_concept += 1

    return {
        'tp_full': tp_full,  # Both span and concept correct
        'span_match_wrong_concept': span_match_wrong_concept,
        'fn_spans': len(fn_spans),  # Missed spans
        'fp_spans': len(fp_spans),  # Extra spans
        'total_gt': len(gt_keys),
        'total_pred': len(pred_keys)
    }


def compute_concept_metrics(pred_df: pd.DataFrame, gt_df: pd.DataFrame) -> dict:
    """Compute concept-level metrics."""
    if 'concept_id' not in pred_df.columns or 'concept_id' not in gt_df.columns:
        return {}

    pred_concepts = set(pred_df['concept_id'].dropna().unique())
    gt_concepts = set(gt_df['concept_id'].dropna().unique())

    overlap = pred_concepts & gt_concepts

    return {
        'unique_pred_concepts': len(pred_concepts),
        'unique_gt_concepts': len(gt_concepts),
        'concept_overlap': len(overlap),
        'concept_coverage': len(overlap) / len(gt_concepts) if gt_concepts else 0
    }


def extract_context_window(text: str, start: int, end: int, window_size: int = 100) -> dict:
    """
    Extract context window around a span.

    Returns dict with:
        - context_before: text before the span
        - mention: the span text itself
        - context_after: text after the span
        - full_context: combined string for display
    """
    if not text:
        return {'context_before': '', 'mention': '', 'context_after': '', 'full_context': ''}

    # Clamp indices
    start = max(0, start)
    end = min(len(text), end)

    # Extract mention
    mention = text[start:end]

    # Extract context before (try to start at word boundary)
    ctx_start = max(0, start - window_size)
    context_before = text[ctx_start:start]
    # Add ellipsis if we truncated
    if ctx_start > 0:
        context_before = '...' + context_before

    # Extract context after (try to end at word boundary)
    ctx_end = min(len(text), end + window_size)
    context_after = text[end:ctx_end]
    # Add ellipsis if we truncated
    if ctx_end < len(text):
        context_after = context_after + '...'

    # Clean up whitespace for display
    context_before = context_before.replace('\n', ' ').replace('\r', ' ')
    context_after = context_after.replace('\n', ' ').replace('\r', ' ')
    mention_clean = mention.replace('\n', ' ').replace('\r', ' ')

    return {
        'context_before': context_before,
        'mention': mention,
        'mention_clean': mention_clean,
        'context_after': context_after,
        'full_context': f"{context_before}[{mention_clean}]{context_after}"
    }


def get_error_examples(pred_df: pd.DataFrame, gt_df: pd.DataFrame,
                       notes_df: pd.DataFrame, n_examples: int = 20,
                       context_window: int = 100, extended_context_window: int = 300,
                       concept_names: Dict[str, str] = None) -> list:
    """
    Get examples of errors for analysis with context windows.

    Returns 4 error types:
    - Wrong Concept: span matched but concept wrong
    - False Negative: missed span entirely
    - False Positive: extra span prediction

    Args:
        context_window: chars before/after for compact view
        extended_context_window: chars before/after for expanded view
        concept_names: dict mapping concept_id -> human-readable name
    """
    concept_names = concept_names or {}
    examples = []

    # Get note texts
    note_texts = dict(zip(notes_df['note_id'], notes_df['text']))

    # Build lookups
    pred_spans = {}
    for _, row in pred_df.iterrows():
        key = (row['note_id'], int(row['start']), int(row['end']))
        pred_spans[key] = str(row.get('concept_id', ''))

    gt_spans = {}
    for _, row in gt_df.iterrows():
        key = (row['note_id'], int(row['start']), int(row['end']))
        gt_spans[key] = str(row.get('concept_id', ''))

    pred_keys = set(pred_spans.keys())
    gt_keys = set(gt_spans.keys())

    # Classify spans
    matching_keys = pred_keys & gt_keys
    fn_keys = gt_keys - pred_keys
    fp_keys = pred_keys - gt_keys

    # Allocate examples across categories
    n_per_category = n_examples // 4

    # 1. Wrong concept examples (span matched but wrong concept)
    wrong_concept_count = 0
    for key in matching_keys:
        if wrong_concept_count >= n_per_category:
            break
        note_id, start, end = key
        gt_cid = gt_spans[key]
        pred_cid = pred_spans[key]
        if gt_cid != pred_cid:
            text = note_texts.get(note_id, '')
            compact_ctx = extract_context_window(text, start, end, context_window)
            extended_ctx = extract_context_window(text, start, end, extended_context_window)

            examples.append({
                'type': 'Wrong Concept',
                'note_id': note_id,
                'start': start,
                'end': end,
                'mention': compact_ctx['mention_clean'][:100],
                'context_before': compact_ctx['context_before'],
                'context_after': compact_ctx['context_after'],
                'extended_context_before': extended_ctx['context_before'],
                'extended_context_after': extended_ctx['context_after'],
                'gt_concept': gt_cid,
                'gt_name': get_concept_name(gt_cid, concept_names, 60),
                'pred_concept': pred_cid,
                'pred_name': get_concept_name(pred_cid, concept_names, 60)
            })
            wrong_concept_count += 1

    # 2. False negatives (missed spans)
    fn_count = 0
    for key in fn_keys:
        if fn_count >= n_per_category:
            break
        note_id, start, end = key
        gt_cid = gt_spans[key]
        text = note_texts.get(note_id, '')
        compact_ctx = extract_context_window(text, start, end, context_window)
        extended_ctx = extract_context_window(text, start, end, extended_context_window)

        examples.append({
            'type': 'Missed Span',
            'note_id': note_id,
            'start': start,
            'end': end,
            'mention': compact_ctx['mention_clean'][:100],
            'context_before': compact_ctx['context_before'],
            'context_after': compact_ctx['context_after'],
            'extended_context_before': extended_ctx['context_before'],
            'extended_context_after': extended_ctx['context_after'],
            'gt_concept': gt_cid,
            'gt_name': get_concept_name(gt_cid, concept_names, 60),
            'pred_concept': '',
            'pred_name': ''
        })
        fn_count += 1

    # 3. False positives (extra predictions)
    fp_count = 0
    for key in fp_keys:
        if fp_count >= n_per_category:
            break
        note_id, start, end = key
        pred_cid = pred_spans[key]
        text = note_texts.get(note_id, '')
        compact_ctx = extract_context_window(text, start, end, context_window)
        extended_ctx = extract_context_window(text, start, end, extended_context_window)

        examples.append({
            'type': 'Extra Prediction',
            'note_id': note_id,
            'start': start,
            'end': end,
            'mention': compact_ctx['mention_clean'][:100],
            'context_before': compact_ctx['context_before'],
            'context_after': compact_ctx['context_after'],
            'extended_context_before': extended_ctx['context_before'],
            'extended_context_after': extended_ctx['context_after'],
            'gt_concept': '',
            'gt_name': '',
            'pred_concept': pred_cid,
            'pred_name': get_concept_name(pred_cid, concept_names, 60)
        })
        fp_count += 1

    return examples


def generate_document_view(
    note_id: str,
    text: str,
    pred_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    concept_names: Dict[str, str] = None
) -> dict:
    """
    Generate HTML for a single document with color-coded spans.

    4 Categories:
    - tp: Span match + concept match (green)
    - wrong_concept: Span match + wrong concept (yellow)
    - fn: Missed span (red)
    - fp: Extra span (orange)

    Returns dict with:
        - html: the rendered document with highlighted spans
        - stats: dict with counts for each category
    """
    concept_names = concept_names or {}

    # Get predictions and ground truth for this note
    note_preds = pred_df[pred_df['note_id'] == note_id].copy()
    note_gt = gt_df[gt_df['note_id'] == note_id].copy()

    # Build span lookups: (start, end) -> concept_id
    pred_spans = {}
    for _, row in note_preds.iterrows():
        key = (int(row['start']), int(row['end']))
        pred_spans[key] = str(row.get('concept_id', ''))

    gt_spans = {}
    for _, row in note_gt.iterrows():
        key = (int(row['start']), int(row['end']))
        gt_spans[key] = str(row.get('concept_id', ''))

    pred_keys = set(pred_spans.keys())
    gt_keys = set(gt_spans.keys())

    # Classify spans into 4 categories
    matching_span_keys = pred_keys & gt_keys
    fn_keys = gt_keys - pred_keys
    fp_keys = pred_keys - gt_keys

    # Build list of all spans with their type
    all_spans = []

    # Matching spans: check if concept is correct
    for s, e in matching_span_keys:
        gt_cid = gt_spans[(s, e)]
        pred_cid = pred_spans[(s, e)]
        gt_name = get_concept_name(gt_cid, concept_names, 40)
        pred_name = get_concept_name(pred_cid, concept_names, 40)

        if gt_cid == pred_cid:
            span_type = 'tp'
        else:
            span_type = 'wrong_concept'

        all_spans.append({
            'start': s, 'end': e, 'type': span_type,
            'gt_concept': gt_cid, 'pred_concept': pred_cid,
            'gt_name': gt_name, 'pred_name': pred_name
        })

    # False negatives (missed spans)
    for s, e in fn_keys:
        gt_cid = gt_spans[(s, e)]
        gt_name = get_concept_name(gt_cid, concept_names, 40)
        all_spans.append({
            'start': s, 'end': e, 'type': 'fn',
            'gt_concept': gt_cid, 'pred_concept': '',
            'gt_name': gt_name, 'pred_name': ''
        })

    # False positives (extra spans)
    for s, e in fp_keys:
        pred_cid = pred_spans[(s, e)]
        pred_name = get_concept_name(pred_cid, concept_names, 40)
        all_spans.append({
            'start': s, 'end': e, 'type': 'fp',
            'gt_concept': '', 'pred_concept': pred_cid,
            'gt_name': '', 'pred_name': pred_name
        })

    # Sort spans by start, then by end (descending for nested)
    all_spans_sorted = sorted(all_spans, key=lambda x: (x['start'], -x['end']))

    # Build output by going through text and inserting spans
    result = []
    last_end = 0

    # Count by type
    counts = {'tp': 0, 'wrong_concept': 0, 'fn': 0, 'fp': 0}

    for span in all_spans_sorted:
        s, e = span['start'], span['end']

        # Skip overlapping spans (take first one)
        if s < last_end:
            continue

        # Add text before this span
        if s > last_end:
            result.append(html_lib.escape(text[last_end:s]))

        # Add the highlighted span
        mention = text[s:e]
        mention_escaped = html_lib.escape(mention)
        span_type = span['type']
        counts[span_type] += 1

        # Build tooltip with concept info
        if span_type == 'tp':
            tooltip = f"CORRECT | {span['gt_concept']}: {span['gt_name']}"
            css_class = "span-tp"
        elif span_type == 'wrong_concept':
            tooltip = f"WRONG CONCEPT | GT: {span['gt_concept']} ({span['gt_name']}) | Pred: {span['pred_concept']} ({span['pred_name']})"
            css_class = "span-wrong-concept"
        elif span_type == 'fn':
            tooltip = f"MISSED | GT: {span['gt_concept']} ({span['gt_name']})"
            css_class = "span-fn"
        else:  # fp
            tooltip = f"EXTRA | Pred: {span['pred_concept']} ({span['pred_name']})"
            css_class = "span-fp"

        result.append(f'<span class="{css_class}" title="{html_lib.escape(tooltip)}">{mention_escaped}</span>')
        last_end = e

    # Add remaining text
    if last_end < len(text):
        result.append(html_lib.escape(text[last_end:]))

    return {
        'html': ''.join(result),
        'stats': {
            'tp': counts['tp'],
            'wrong_concept': counts['wrong_concept'],
            'fn': counts['fn'],
            'fp': counts['fp'],
            'total_gt': len(gt_keys),
            'total_pred': len(pred_keys)
        }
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
    concept_names: Dict[str, str] = None
):
    """Generate HTML report with context viewing for error analysis."""
    concept_names = concept_names or {}

    # Compute metrics
    iou_metrics = compute_iou_metrics(pred_df, gt_df)
    span_metrics = compute_span_metrics(pred_df, gt_df)
    linking_metrics = compute_linking_metrics(pred_df, gt_df)
    combined_metrics = compute_combined_metrics(pred_df, gt_df)
    concept_metrics = compute_concept_metrics(pred_df, gt_df)
    error_examples = get_error_examples(
        pred_df, gt_df, notes_df,
        n_examples=n_examples,
        context_window=context_window,
        extended_context_window=extended_context_window,
        concept_names=concept_names
    )

    # Combine all metrics
    all_metrics = {**metrics, **iou_metrics, **span_metrics, **linking_metrics, **combined_metrics, **concept_metrics}

    # Get note-level stats
    pred_notes = pred_df['note_id'].nunique()
    gt_notes = gt_df['note_id'].nunique()

    # Generate HTML with simple professional styling
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <style>
        * {{ box-sizing: border-box; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            line-height: 1.6;
            color: #333;
            max-width: 1000px;
            margin: 0 auto;
            padding: 20px;
            background: #fff;
        }}
        h1 {{ color: #222; border-bottom: 2px solid #333; padding-bottom: 10px; }}
        h2 {{ color: #444; margin-top: 30px; }}
        .card {{
            border: 1px solid #ddd;
            padding: 20px;
            margin: 20px 0;
        }}
        .metrics-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
            gap: 15px;
        }}
        .metric-box {{
            border: 1px solid #ccc;
            padding: 15px;
            text-align: center;
        }}
        .metric-box.primary {{ border: 2px solid #333; background: #f9f9f9; }}
        .metric-value {{ font-size: 1.8em; font-weight: bold; color: #222; }}
        .metric-label {{ font-size: 0.85em; color: #666; }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 15px 0;
            font-size: 0.9em;
        }}
        th, td {{
            padding: 10px;
            text-align: left;
            border: 1px solid #ddd;
        }}
        th {{ background: #f5f5f5; font-weight: 600; }}
        .error-fn {{ background: #fff0f0; }}
        .error-fp {{ background: #f5f5f5; }}
        .error-wrong-concept {{ background: #fffbf0; }}
        .tag {{
            display: inline-block;
            padding: 2px 6px;
            font-size: 0.75em;
            font-weight: bold;
        }}
        .tag-fn {{ background: #d9534f; color: white; }}
        .tag-fp {{ background: #f0ad4e; color: white; }}
        .summary {{
            display: flex;
            gap: 20px;
            flex-wrap: wrap;
            margin: 15px 0;
            font-size: 0.9em;
        }}
        .summary span {{ color: #666; }}
        .timestamp {{ color: #888; font-size: 0.85em; }}

        /* Context display styles */
        .context-cell {{
            font-family: 'SF Mono', 'Monaco', 'Inconsolata', 'Fira Code', monospace;
            font-size: 0.85em;
            line-height: 1.4;
            max-width: 500px;
        }}
        .context-before {{ color: #666; }}
        .context-after {{ color: #666; }}
        .mention-highlight {{
            background: #fff3cd;
            padding: 1px 3px;
            border-radius: 2px;
            font-weight: 600;
            color: #333;
        }}
        .error-fn .mention-highlight {{ background: #f8d7da; }}
        .error-fp .mention-highlight {{ background: #fff3cd; }}

        /* Expandable row styles */
        .error-row {{ cursor: pointer; }}
        .error-row:hover {{ background: #f0f0f0 !important; }}
        .expanded-row {{ display: none; background: #fafafa; }}
        .expanded-row.show {{ display: table-row; }}
        .expanded-content {{
            padding: 15px;
            font-family: 'SF Mono', 'Monaco', 'Inconsolata', 'Fira Code', monospace;
            font-size: 0.9em;
            line-height: 1.6;
            white-space: pre-wrap;
            word-break: break-word;
        }}
        .expand-icon {{
            display: inline-block;
            width: 16px;
            transition: transform 0.2s;
        }}
        .error-row.active .expand-icon {{ transform: rotate(90deg); }}
        .context-label {{
            font-weight: 600;
            color: #555;
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            margin-bottom: 5px;
        }}
        .context-info {{
            font-size: 0.8em;
            color: #888;
            margin-top: 10px;
        }}

        /* Document viewer styles */
        .doc-viewer {{
            margin: 20px 0;
        }}
        .doc-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 10px 15px;
            background: #f5f5f5;
            border: 1px solid #ddd;
            cursor: pointer;
        }}
        .doc-header:hover {{
            background: #eee;
        }}
        .doc-title {{
            font-weight: 600;
            font-size: 0.95em;
        }}
        .doc-stats {{
            display: flex;
            gap: 15px;
            font-size: 0.85em;
        }}
        .doc-stats .stat-tp {{ color: #28a745; font-weight: 600; }}
        .doc-stats .stat-fn {{ color: #dc3545; font-weight: 600; }}
        .doc-stats .stat-fp {{ color: #fd7e14; font-weight: 600; }}
        .doc-content {{
            display: none;
            padding: 15px;
            border: 1px solid #ddd;
            border-top: none;
            font-family: 'SF Mono', 'Monaco', 'Inconsolata', 'Fira Code', monospace;
            font-size: 0.85em;
            line-height: 1.6;
            white-space: pre-wrap;
            word-break: break-word;
            max-height: 600px;
            overflow-y: auto;
            background: #fefefe;
        }}
        .doc-content.show {{
            display: block;
        }}
        .doc-header.active {{
            background: #e8e8e8;
        }}
        .doc-expand-icon {{
            transition: transform 0.2s;
        }}
        .doc-header.active .doc-expand-icon {{
            transform: rotate(90deg);
        }}

        /* Span highlight colors for document view */
        .span-tp {{
            background: #d4edda;
            border-bottom: 2px solid #28a745;
            padding: 1px 2px;
            border-radius: 2px;
            cursor: help;
        }}
        .span-wrong-concept {{
            background: #fff3cd;
            border-bottom: 2px solid #ffc107;
            padding: 1px 2px;
            border-radius: 2px;
            cursor: help;
        }}
        .span-fn {{
            background: #f8d7da;
            border-bottom: 2px solid #dc3545;
            padding: 1px 2px;
            border-radius: 2px;
            cursor: help;
        }}
        .span-fp {{
            background: #e2e3e5;
            border-bottom: 2px solid #6c757d;
            padding: 1px 2px;
            border-radius: 2px;
            cursor: help;
        }}

        /* Legend */
        .legend {{
            display: flex;
            gap: 15px;
            margin-bottom: 15px;
            font-size: 0.85em;
            flex-wrap: wrap;
        }}
        .legend-item {{
            display: flex;
            align-items: center;
            gap: 5px;
        }}
        .legend-color {{
            width: 20px;
            height: 14px;
            border-radius: 2px;
        }}
        .legend-color.tp {{ background: #d4edda; border-bottom: 2px solid #28a745; }}
        .legend-color.wrong-concept {{ background: #fff3cd; border-bottom: 2px solid #ffc107; }}
        .legend-color.fn {{ background: #f8d7da; border-bottom: 2px solid #dc3545; }}
        .legend-color.fp {{ background: #e2e3e5; border-bottom: 2px solid #6c757d; }}

        /* Metrics sections */
        .metrics-section {{
            margin: 20px 0;
            padding: 15px;
            border: 1px solid #ddd;
            background: #fafafa;
        }}
        .metrics-section h3 {{
            margin-top: 0;
            color: #333;
            font-size: 1.1em;
        }}
        .metrics-section .metric-row {{
            display: flex;
            justify-content: space-between;
            padding: 5px 0;
            border-bottom: 1px solid #eee;
        }}
        .metrics-section .metric-row:last-child {{
            border-bottom: none;
        }}
    </style>
</head>
<body>
    <h1>{title}</h1>
    <p class="timestamp">Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>

    <div class="summary">
        <div><strong>Predictions:</strong> <span>{len(pred_df):,}</span></div>
        <div><strong>Ground Truth:</strong> <span>{len(gt_df):,}</span></div>
        <div><strong>Notes:</strong> <span>{pred_notes}</span></div>
    </div>

    <div class="card">
        <h2>Overall Performance</h2>
        <div class="metrics-grid">
            <div class="metric-box primary">
                <div class="metric-value">{all_metrics.get('macro_iou', 0):.4f}</div>
                <div class="metric-label">Macro IoU</div>
            </div>
            <div class="metric-box">
                <div class="metric-value">{all_metrics.get('tp_full', 0):,}</div>
                <div class="metric-label">Fully Correct (span + concept)</div>
            </div>
            <div class="metric-box">
                <div class="metric-value">{all_metrics.get('span_match_wrong_concept', 0):,}</div>
                <div class="metric-label">Wrong Concept</div>
            </div>
            <div class="metric-box">
                <div class="metric-value">{all_metrics.get('fn_spans', 0):,}</div>
                <div class="metric-label">Missed Spans</div>
            </div>
        </div>
    </div>

    <div class="card">
        <h2>Stage 1: Mention Detection</h2>
        <p style="color: #666; font-size: 0.9em; margin-bottom: 15px;">Did we find the correct text spans? (ignores concept ID)</p>
        <div class="metrics-grid">
            <div class="metric-box">
                <div class="metric-value">{all_metrics.get('span_precision', 0):.1%}</div>
                <div class="metric-label">Precision</div>
            </div>
            <div class="metric-box">
                <div class="metric-value">{all_metrics.get('span_recall', 0):.1%}</div>
                <div class="metric-label">Recall</div>
            </div>
            <div class="metric-box">
                <div class="metric-value">{all_metrics.get('span_f1', 0):.1%}</div>
                <div class="metric-label">F1 Score</div>
            </div>
        </div>
        <table style="margin-top: 15px;">
            <tr><th>Category</th><th>Count</th><th>Description</th></tr>
            <tr><td>Span TP</td><td>{all_metrics.get('span_tp', 0):,}</td><td>Predicted span matches GT span (position only)</td></tr>
            <tr><td>Span FP</td><td>{all_metrics.get('span_fp', 0):,}</td><td>Predicted span not in GT (extra prediction)</td></tr>
            <tr><td>Span FN</td><td>{all_metrics.get('span_fn', 0):,}</td><td>GT span not predicted (missed)</td></tr>
        </table>
    </div>

    <div class="card">
        <h2>Stage 2: Concept Linking</h2>
        <p style="color: #666; font-size: 0.9em; margin-bottom: 15px;">For correctly detected spans, did we link to the right SNOMED concept?</p>
        <div class="metrics-grid">
            <div class="metric-box" style="border-color: #28a745;">
                <div class="metric-value" style="color: #28a745;">{all_metrics.get('linking_accuracy', 0):.1%}</div>
                <div class="metric-label">Linking Accuracy</div>
            </div>
            <div class="metric-box">
                <div class="metric-value">{all_metrics.get('linking_correct', 0):,}</div>
                <div class="metric-label">Correct Concept</div>
            </div>
            <div class="metric-box">
                <div class="metric-value">{all_metrics.get('linking_wrong', 0):,}</div>
                <div class="metric-label">Wrong Concept</div>
            </div>
        </div>
        <table style="margin-top: 15px;">
            <tr><th>Category</th><th>Count</th><th>Description</th></tr>
            <tr style="background: #d4edda;"><td>Correct</td><td>{all_metrics.get('linking_correct', 0):,}</td><td>Span matched AND concept ID matched</td></tr>
            <tr style="background: #fff3cd;"><td>Wrong Concept</td><td>{all_metrics.get('linking_wrong', 0):,}</td><td>Span matched BUT concept ID wrong</td></tr>
        </table>
    </div>

    <div class="card">
        <h2>Document Viewer</h2>
        <p style="color: #666; font-size: 0.9em;">Click a document to expand. Hover over spans to see concept details.</p>
        <div class="legend">
            <div class="legend-item"><div class="legend-color tp"></div> Correct (span + concept)</div>
            <div class="legend-item"><div class="legend-color wrong-concept"></div> Wrong Concept (span ok)</div>
            <div class="legend-item"><div class="legend-color fn"></div> Missed (not detected)</div>
            <div class="legend-item"><div class="legend-color fp"></div> Extra (false prediction)</div>
        </div>
"""

    # Generate document views for all notes
    note_texts = dict(zip(notes_df['note_id'], notes_df['text']))
    note_ids = sorted(pred_df['note_id'].unique())

    for doc_idx, note_id in enumerate(note_ids):
        text = note_texts.get(note_id, '')
        if not text:
            continue

        doc_view = generate_document_view(note_id, text, pred_df, gt_df, concept_names)
        stats = doc_view['stats']

        html += f"""        <div class="doc-viewer">
            <div class="doc-header" data-doc="{doc_idx}">
                <div>
                    <span class="doc-expand-icon">&#9654;</span>
                    <span class="doc-title">{note_id}</span>
                </div>
                <div class="doc-stats">
                    <span class="stat-tp" title="Correct (span + concept)">{stats['tp']}</span>
                    <span style="color: #ffc107;" title="Wrong concept">{stats['wrong_concept']}</span>
                    <span class="stat-fn" title="Missed spans">{stats['fn']}</span>
                    <span class="stat-fp" title="Extra predictions">{stats['fp']}</span>
                </div>
            </div>
            <div class="doc-content" data-doc-content="{doc_idx}">{doc_view['html']}</div>
        </div>
"""

    html += f"""    </div>

    <div class="card">
        <h2>Error Analysis (Sample)</h2>
        <p style="color: #666; font-size: 0.9em;">Click any row to expand and see more context. Shows concept names for easier analysis.</p>
        <table id="error-table">
            <tr>
                <th style="width: 30px;"></th>
                <th>Type</th>
                <th>Context</th>
                <th>Concepts</th>
            </tr>
"""

    for idx, ex in enumerate(error_examples):
        error_type = ex['type']

        # Determine styling based on error type
        if error_type == 'Wrong Concept':
            error_class = 'error-wrong-concept'
            tag_class = 'tag-wrong-concept'
            tag_text = 'WRONG'
            tag_style = 'background: #ffc107; color: #000;'
        elif error_type == 'Missed Span':
            error_class = 'error-fn'
            tag_class = 'tag-fn'
            tag_text = 'MISSED'
            tag_style = 'background: #dc3545; color: white;'
        else:  # Extra Prediction
            error_class = 'error-fp'
            tag_class = 'tag-fp'
            tag_text = 'EXTRA'
            tag_style = 'background: #6c757d; color: white;'

        # Escape HTML in context strings
        ctx_before = html_lib.escape(ex.get('context_before', ''))
        ctx_after = html_lib.escape(ex.get('context_after', ''))
        mention = html_lib.escape(ex.get('mention', ''))
        ext_ctx_before = html_lib.escape(ex.get('extended_context_before', ''))
        ext_ctx_after = html_lib.escape(ex.get('extended_context_after', ''))

        # Concept display with names
        gt_concept = ex.get('gt_concept', '')
        gt_name = ex.get('gt_name', '')
        pred_concept = ex.get('pred_concept', '')
        pred_name = ex.get('pred_name', '')

        if gt_concept and pred_concept:
            # Wrong concept - show both
            concept_html = f"""<div style="font-size: 0.85em;">
                <div style="color: #28a745;"><strong>GT:</strong> {html_lib.escape(gt_name)}</div>
                <div style="color: #888; font-size: 0.9em;">{gt_concept}</div>
                <div style="color: #dc3545; margin-top: 5px;"><strong>Pred:</strong> {html_lib.escape(pred_name)}</div>
                <div style="color: #888; font-size: 0.9em;">{pred_concept}</div>
            </div>"""
        elif gt_concept:
            # Missed - show GT only
            concept_html = f"""<div style="font-size: 0.85em;">
                <div><strong>GT:</strong> {html_lib.escape(gt_name)}</div>
                <div style="color: #888; font-size: 0.9em;">{gt_concept}</div>
            </div>"""
        else:
            # Extra - show pred only
            concept_html = f"""<div style="font-size: 0.85em;">
                <div><strong>Pred:</strong> {html_lib.escape(pred_name)}</div>
                <div style="color: #888; font-size: 0.9em;">{pred_concept}</div>
            </div>"""

        html += f"""            <tr class="{error_class} error-row" data-row="{idx}">
                <td><span class="expand-icon">&#9654;</span></td>
                <td><span class="tag" style="{tag_style}">{tag_text}</span><br><small>{ex['note_id'][:12]}...</small></td>
                <td class="context-cell">
                    <span class="context-before">{ctx_before}</span><span class="mention-highlight">{mention}</span><span class="context-after">{ctx_after}</span>
                </td>
                <td>{concept_html}</td>
            </tr>
            <tr class="expanded-row" data-expanded="{idx}">
                <td colspan="4">
                    <div class="expanded-content">
                        <div class="context-label">Extended Context:</div>
                        <span class="context-before">{ext_ctx_before}</span><span class="mention-highlight">{mention}</span><span class="context-after">{ext_ctx_after}</span>
                        <div class="context-info">
                            Note: {ex['note_id']} | Span: [{ex['start']}-{ex['end']}]
                        </div>
                    </div>
                </td>
            </tr>
"""

    html += """        </table>
    </div>

    <script>
        // Expandable row functionality for error table
        document.querySelectorAll('.error-row').forEach(row => {
            row.addEventListener('click', () => {
                const rowId = row.dataset.row;
                const expandedRow = document.querySelector(`[data-expanded="${rowId}"]`);
                row.classList.toggle('active');
                expandedRow.classList.toggle('show');
            });
        });

        // Document viewer toggle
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
    with open(output_path, 'w') as f:
        f.write(html)

    print(f"Report saved to: {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(description='Generate HTML Evaluation Report')
    parser.add_argument('--predictions', '-p', required=True, help='Predictions CSV file')
    parser.add_argument('--ground-truth', '-g', required=True, help='Ground truth CSV file')
    parser.add_argument('--notes', '-n', required=True, help='Notes CSV file with text')
    parser.add_argument('--terms', default='research/data/snomedgraph/terms.parquet',
                        help='SNOMED terms parquet file for concept names')
    parser.add_argument('--metrics', '-m', default=None, help='Optional metrics JSON file')
    parser.add_argument('--output', '-o', default='research/results/eval_report.html', help='Output HTML file')
    parser.add_argument('--title', '-t', default='SNOMED CT Entity Linking Evaluation Report', help='Report title')

    # Context window arguments for error analysis
    parser.add_argument('--context-window', type=int, default=100,
                        help='Chars before/after span in compact view (default: 100)')
    parser.add_argument('--extended-context', type=int, default=300,
                        help='Chars before/after span in expanded view (default: 300)')
    parser.add_argument('--n-examples', type=int, default=50,
                        help='Number of error examples to show (default: 50)')

    args = parser.parse_args()

    # Load data
    print(f"Loading predictions: {args.predictions}")
    pred_df = pd.read_csv(args.predictions)

    print(f"Loading ground truth: {args.ground_truth}")
    gt_df = pd.read_csv(args.ground_truth)

    print(f"Loading notes: {args.notes}")
    notes_df = pd.read_csv(args.notes)

    # Filter GT to only notes in predictions
    pred_note_ids = set(pred_df['note_id'].unique())
    gt_df = gt_df[gt_df['note_id'].isin(pred_note_ids)]
    print(f"Filtered GT to {len(gt_df)} annotations for {len(pred_note_ids)} notes")

    # Load concept names for human-readable display
    print(f"Loading concept names: {args.terms}")
    # Use shared loader if available
    if _load_concept_names is not None:
        concept_names = _load_concept_names(args.terms)
    else:
        concept_names = load_concept_names(args.terms)
    print(f"Loaded {len(concept_names):,} concept names")

    # Load metrics if provided
    metrics = {}
    if args.metrics:
        metrics = load_metrics_json(Path(args.metrics))

    print(f"Context window: {args.context_window} chars | Extended: {args.extended_context} chars")

    # Generate report
    if _generate_html_report is not None:
        output_path = _generate_html_report(
            pred_df=pred_df,
            gt_df=gt_df,
            notes_df=notes_df,
            metrics=metrics,
            output_path=Path(args.output),
            title=args.title,
            context_window=args.context_window,
            extended_context_window=args.extended_context,
            n_examples=args.n_examples,
            concept_names=concept_names,
        )
        print(f"Report saved to: {output_path}")
    else:
        output_path = generate_html_report(
            pred_df=pred_df,
            gt_df=gt_df,
            notes_df=notes_df,
            metrics=metrics,
            output_path=Path(args.output),
            title=args.title,
            context_window=args.context_window,
            extended_context_window=args.extended_context,
            n_examples=args.n_examples,
            concept_names=concept_names,
        )
        print(f"Report saved to: {output_path}")


if __name__ == '__main__':
    main()
