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
import pandas as pd
import numpy as np
import scipy.sparse as sp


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
    """Compute span-level precision, recall, F1."""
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
                       context_window: int = 100, extended_context_window: int = 300) -> list:
    """
    Get examples of errors for analysis with context windows.

    Args:
        context_window: chars before/after for compact view (matches what model sees)
        extended_context_window: chars before/after for expanded view
    """
    examples = []

    # Get note texts
    note_texts = dict(zip(notes_df['note_id'], notes_df['text']))

    # Find false negatives (missed entities)
    pred_spans = set()
    for _, row in pred_df.iterrows():
        pred_spans.add((row['note_id'], row['start'], row['end']))

    fn_count = 0
    for _, row in gt_df.iterrows():
        key = (row['note_id'], row['start'], row['end'])
        if key not in pred_spans and fn_count < n_examples // 2:
            text = note_texts.get(row['note_id'], '')

            # Extract both compact and extended context
            compact_ctx = extract_context_window(text, row['start'], row['end'], context_window)
            extended_ctx = extract_context_window(text, row['start'], row['end'], extended_context_window)

            examples.append({
                'type': 'False Negative (Missed)',
                'note_id': row['note_id'],
                'start': row['start'],
                'end': row['end'],
                'mention': compact_ctx['mention_clean'][:100],
                'context_before': compact_ctx['context_before'],
                'context_after': compact_ctx['context_after'],
                'extended_context_before': extended_ctx['context_before'],
                'extended_context_after': extended_ctx['context_after'],
                'gt_concept': row.get('concept_id', ''),
                'pred_concept': ''
            })
            fn_count += 1

    # Find false positives (extra predictions)
    gt_spans = set()
    for _, row in gt_df.iterrows():
        gt_spans.add((row['note_id'], row['start'], row['end']))

    fp_count = 0
    for _, row in pred_df.iterrows():
        key = (row['note_id'], row['start'], row['end'])
        if key not in gt_spans and fp_count < n_examples // 2:
            text = note_texts.get(row['note_id'], '')

            # Extract both compact and extended context
            compact_ctx = extract_context_window(text, row['start'], row['end'], context_window)
            extended_ctx = extract_context_window(text, row['start'], row['end'], extended_context_window)

            examples.append({
                'type': 'False Positive (Extra)',
                'note_id': row['note_id'],
                'start': row['start'],
                'end': row['end'],
                'mention': compact_ctx['mention_clean'][:100],
                'context_before': compact_ctx['context_before'],
                'context_after': compact_ctx['context_after'],
                'extended_context_before': extended_ctx['context_before'],
                'extended_context_after': extended_ctx['context_after'],
                'gt_concept': '',
                'pred_concept': row.get('concept_id', '')
            })
            fp_count += 1

    return examples


def generate_document_view(
    note_id: str,
    text: str,
    pred_df: pd.DataFrame,
    gt_df: pd.DataFrame
) -> dict:
    """
    Generate HTML for a single document with color-coded spans.

    Returns dict with:
        - html: the rendered document with highlighted spans
        - stats: dict with TP, FN, FP counts
    """
    # Get predictions and ground truth for this note
    note_preds = pred_df[pred_df['note_id'] == note_id].copy()
    note_gt = gt_df[gt_df['note_id'] == note_id].copy()

    # Build span sets for classification
    pred_spans = set()
    for _, row in note_preds.iterrows():
        pred_spans.add((int(row['start']), int(row['end']), str(row.get('concept_id', ''))))

    gt_spans = set()
    for _, row in note_gt.iterrows():
        gt_spans.add((int(row['start']), int(row['end']), str(row.get('concept_id', ''))))

    # Classify each span
    # TP: in both pred and GT (exact match including concept_id)
    # For span-level: TP if (start, end) matches, regardless of concept
    pred_span_positions = {(s, e) for s, e, _ in pred_spans}
    gt_span_positions = {(s, e) for s, e, _ in gt_spans}

    tp_positions = pred_span_positions & gt_span_positions
    fn_positions = gt_span_positions - pred_span_positions
    fp_positions = pred_span_positions - gt_span_positions

    # Build list of all spans with their type
    all_spans = []
    for s, e in tp_positions:
        # Get concept IDs
        gt_cid = next((c for ss, ee, c in gt_spans if ss == s and ee == e), '')
        pred_cid = next((c for ss, ee, c in pred_spans if ss == s and ee == e), '')
        all_spans.append({
            'start': s, 'end': e, 'type': 'tp',
            'gt_concept': gt_cid, 'pred_concept': pred_cid
        })
    for s, e in fn_positions:
        gt_cid = next((c for ss, ee, c in gt_spans if ss == s and ee == e), '')
        all_spans.append({
            'start': s, 'end': e, 'type': 'fn',
            'gt_concept': gt_cid, 'pred_concept': ''
        })
    for s, e in fp_positions:
        pred_cid = next((c for ss, ee, c in pred_spans if ss == s and ee == e), '')
        all_spans.append({
            'start': s, 'end': e, 'type': 'fp',
            'gt_concept': '', 'pred_concept': pred_cid
        })

    # Sort by start position
    all_spans.sort(key=lambda x: (x['start'], -x['end']))

    # Build HTML by inserting span tags
    # Handle overlapping spans by processing from end to start
    all_spans_rev = sorted(all_spans, key=lambda x: x['start'], reverse=True)

    html_text = html_lib.escape(text)

    # We need to handle overlaps - for simplicity, process non-overlapping first
    # Convert to list for character manipulation
    chars = list(html_text)

    # Track inserted positions to adjust offsets
    for span in all_spans_rev:
        s, e = span['start'], span['end']
        span_type = span['type']

        # Get the text for this span
        mention = text[s:e]
        mention_escaped = html_lib.escape(mention)

        # Create tooltip with concept info
        if span_type == 'tp':
            tooltip = f"TP | GT: {span['gt_concept']} | Pred: {span['pred_concept']}"
            css_class = "span-tp"
        elif span_type == 'fn':
            tooltip = f"FN (Missed) | GT: {span['gt_concept']}"
            css_class = "span-fn"
        else:
            tooltip = f"FP (Extra) | Pred: {span['pred_concept']}"
            css_class = "span-fp"

        # Build the span HTML
        span_html = f'<span class="{css_class}" title="{tooltip}">{mention_escaped}</span>'

        # Find position in escaped text (approximate - may have issues with special chars)
        # For simplicity, we'll rebuild the document differently
        pass

    # Simpler approach: rebuild document with markers
    # Sort spans by start, then by end (descending for nested)
    all_spans_sorted = sorted(all_spans, key=lambda x: (x['start'], -x['end']))

    # Build output by going through text and inserting spans
    result = []
    last_end = 0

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

        if span_type == 'tp':
            tooltip = f"TP | GT: {span['gt_concept']} | Pred: {span['pred_concept']}"
            css_class = "span-tp"
        elif span_type == 'fn':
            tooltip = f"FN (Missed) | GT: {span['gt_concept']}"
            css_class = "span-fn"
        else:
            tooltip = f"FP (Extra) | Pred: {span['pred_concept']}"
            css_class = "span-fp"

        result.append(f'<span class="{css_class}" title="{html_lib.escape(tooltip)}">{mention_escaped}</span>')
        last_end = e

    # Add remaining text
    if last_end < len(text):
        result.append(html_lib.escape(text[last_end:]))

    return {
        'html': ''.join(result),
        'stats': {
            'tp': len(tp_positions),
            'fn': len(fn_positions),
            'fp': len(fp_positions),
            'total_gt': len(gt_span_positions),
            'total_pred': len(pred_span_positions)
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
    n_examples: int = 50
):
    """Generate HTML report with context viewing for error analysis."""

    # Compute metrics
    iou_metrics = compute_iou_metrics(pred_df, gt_df)
    span_metrics = compute_span_metrics(pred_df, gt_df)
    concept_metrics = compute_concept_metrics(pred_df, gt_df)
    error_examples = get_error_examples(
        pred_df, gt_df, notes_df,
        n_examples=n_examples,
        context_window=context_window,
        extended_context_window=extended_context_window
    )

    # Combine all metrics
    all_metrics = {**metrics, **iou_metrics, **span_metrics, **concept_metrics}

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
        .error-fp {{ background: #fffbf0; }}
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
        .span-fn {{
            background: #f8d7da;
            border-bottom: 2px solid #dc3545;
            padding: 1px 2px;
            border-radius: 2px;
            cursor: help;
        }}
        .span-fp {{
            background: #fff3cd;
            border-bottom: 2px solid #fd7e14;
            padding: 1px 2px;
            border-radius: 2px;
            cursor: help;
        }}

        /* Legend */
        .legend {{
            display: flex;
            gap: 20px;
            margin-bottom: 15px;
            font-size: 0.9em;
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
        .legend-color.fn {{ background: #f8d7da; border-bottom: 2px solid #dc3545; }}
        .legend-color.fp {{ background: #fff3cd; border-bottom: 2px solid #fd7e14; }}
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
        <h2>Key Metrics</h2>
        <div class="metrics-grid">
            <div class="metric-box primary">
                <div class="metric-value">{all_metrics.get('macro_iou', 0):.4f}</div>
                <div class="metric-label">Macro IoU (Character-level)</div>
            </div>
            <div class="metric-box">
                <div class="metric-value">{all_metrics.get('span_precision', 0):.1%}</div>
                <div class="metric-label">Span Precision</div>
            </div>
            <div class="metric-box">
                <div class="metric-value">{all_metrics.get('span_recall', 0):.1%}</div>
                <div class="metric-label">Span Recall</div>
            </div>
            <div class="metric-box">
                <div class="metric-value">{all_metrics.get('span_f1', 0):.1%}</div>
                <div class="metric-label">Span F1</div>
            </div>
        </div>
    </div>

    <div class="card">
        <h2>Detailed Metrics</h2>
        <table>
            <tr><th>Metric</th><th>Value</th></tr>
            <tr><td>Macro-averaged Character IoU</td><td><strong>{all_metrics.get('macro_iou', 0):.4f}</strong></td></tr>
            <tr><td>Unique Concept Classes</td><td>{all_metrics.get('num_classes', 0):,}</td></tr>
            <tr><td>True Positives (exact span)</td><td>{all_metrics.get('span_tp', 0):,}</td></tr>
            <tr><td>False Positives</td><td>{all_metrics.get('span_fp', 0):,}</td></tr>
            <tr><td>False Negatives</td><td>{all_metrics.get('span_fn', 0):,}</td></tr>
            <tr><td>Unique Predicted Concepts</td><td>{all_metrics.get('unique_pred_concepts', 0):,}</td></tr>
            <tr><td>Unique GT Concepts</td><td>{all_metrics.get('unique_gt_concepts', 0):,}</td></tr>
            <tr><td>Concept Overlap</td><td>{all_metrics.get('concept_overlap', 0):,} ({all_metrics.get('concept_coverage', 0):.1%})</td></tr>
        </table>
    </div>

    <div class="card">
        <h2>Document Viewer</h2>
        <p style="color: #666; font-size: 0.9em;">Click a document to expand and see the full text with highlighted spans. Hover over spans to see concept IDs.</p>
        <div class="legend">
            <div class="legend-item"><div class="legend-color tp"></div> True Positive (correct)</div>
            <div class="legend-item"><div class="legend-color fn"></div> False Negative (missed)</div>
            <div class="legend-item"><div class="legend-color fp"></div> False Positive (extra)</div>
        </div>
"""

    # Generate document views for all notes
    note_texts = dict(zip(notes_df['note_id'], notes_df['text']))
    note_ids = sorted(pred_df['note_id'].unique())

    for doc_idx, note_id in enumerate(note_ids):
        text = note_texts.get(note_id, '')
        if not text:
            continue

        doc_view = generate_document_view(note_id, text, pred_df, gt_df)
        stats = doc_view['stats']

        html += f"""        <div class="doc-viewer">
            <div class="doc-header" data-doc="{doc_idx}">
                <div>
                    <span class="doc-expand-icon">&#9654;</span>
                    <span class="doc-title">{note_id}</span>
                </div>
                <div class="doc-stats">
                    <span class="stat-tp">TP: {stats['tp']}</span>
                    <span class="stat-fn">FN: {stats['fn']}</span>
                    <span class="stat-fp">FP: {stats['fp']}</span>
                    <span>({stats['total_pred']} pred / {stats['total_gt']} GT)</span>
                </div>
            </div>
            <div class="doc-content" data-doc-content="{doc_idx}">{doc_view['html']}</div>
        </div>
"""

    html += f"""    </div>

    <div class="card">
        <h2>Error Analysis (Sample)</h2>
        <p style="color: #666; font-size: 0.9em;">Click any row to expand and see more context ({extended_context_window} chars). Compact view shows {context_window} chars around the span.</p>
        <table id="error-table">
            <tr>
                <th style="width: 30px;"></th>
                <th>Type</th>
                <th>Context (click to expand)</th>
                <th>Concept IDs</th>
            </tr>
"""

    for idx, ex in enumerate(error_examples):
        error_class = 'error-fn' if 'Negative' in ex['type'] else 'error-fp'
        tag_class = 'tag-fn' if 'Negative' in ex['type'] else 'tag-fp'
        tag_text = 'FN' if 'Negative' in ex['type'] else 'FP'

        # Escape HTML in context strings
        ctx_before = html_lib.escape(ex.get('context_before', ''))
        ctx_after = html_lib.escape(ex.get('context_after', ''))
        mention = html_lib.escape(ex.get('mention', ''))
        ext_ctx_before = html_lib.escape(ex.get('extended_context_before', ''))
        ext_ctx_after = html_lib.escape(ex.get('extended_context_after', ''))

        # Concept display
        gt_concept = ex.get('gt_concept', '')
        pred_concept = ex.get('pred_concept', '')
        if gt_concept and pred_concept:
            concept_html = f"GT: {gt_concept}<br>Pred: {pred_concept}"
        elif gt_concept:
            concept_html = f"GT: {gt_concept}"
        else:
            concept_html = f"Pred: {pred_concept}"

        html += f"""            <tr class="{error_class} error-row" data-row="{idx}">
                <td><span class="expand-icon">&#9654;</span></td>
                <td><span class="tag {tag_class}">{tag_text}</span><br><small>{ex['note_id'][:12]}...</small></td>
                <td class="context-cell">
                    <span class="context-before">{ctx_before}</span><span class="mention-highlight">{mention}</span><span class="context-after">{ctx_after}</span>
                </td>
                <td>{concept_html}</td>
            </tr>
            <tr class="expanded-row" data-expanded="{idx}">
                <td colspan="4">
                    <div class="expanded-content">
                        <div class="context-label">Extended Context ({extended_context_window} chars):</div>
                        <span class="context-before">{ext_ctx_before}</span><span class="mention-highlight">{mention}</span><span class="context-after">{ext_ctx_after}</span>
                        <div class="context-info">
                            Note: {ex['note_id']} | Span: [{ex['start']}-{ex['end']}] | GT: {gt_concept or 'N/A'} | Pred: {pred_concept or 'N/A'}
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

    <div class="card">
        <h2>Interpretation Guide</h2>
        <ul>
            <li><strong>Span Precision:</strong> % of predicted spans that match ground truth exactly</li>
            <li><strong>Span Recall:</strong> % of ground truth spans that were predicted</li>
            <li><strong>Concept Coverage:</strong> % of unique GT concepts that appear in predictions</li>
            <li><strong>FN (False Negative):</strong> Entity in ground truth but not predicted (missed)</li>
            <li><strong>FP (False Positive):</strong> Entity predicted but not in ground truth (extra)</li>
        </ul>
    </div>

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

    # Load metrics if provided
    metrics = {}
    if args.metrics:
        metrics = load_metrics_json(Path(args.metrics))

    print(f"Context window: {args.context_window} chars | Extended: {args.extended_context} chars")

    # Generate report
    generate_html_report(
        pred_df=pred_df,
        gt_df=gt_df,
        notes_df=notes_df,
        metrics=metrics,
        output_path=Path(args.output),
        title=args.title,
        context_window=args.context_window,
        extended_context_window=args.extended_context,
        n_examples=args.n_examples
    )


if __name__ == '__main__':
    main()
