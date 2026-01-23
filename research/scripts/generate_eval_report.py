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


def get_error_examples(pred_df: pd.DataFrame, gt_df: pd.DataFrame,
                       notes_df: pd.DataFrame, n_examples: int = 20) -> list:
    """Get examples of errors for analysis."""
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
            mention = text[row['start']:row['end']] if text else ''
            examples.append({
                'type': 'False Negative (Missed)',
                'note_id': row['note_id'],
                'start': row['start'],
                'end': row['end'],
                'mention': mention[:50],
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
            mention = text[row['start']:row['end']] if text else ''
            examples.append({
                'type': 'False Positive (Extra)',
                'note_id': row['note_id'],
                'start': row['start'],
                'end': row['end'],
                'mention': mention[:50],
                'gt_concept': '',
                'pred_concept': row.get('concept_id', '')
            })
            fp_count += 1

    return examples


def generate_html_report(
    pred_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    notes_df: pd.DataFrame,
    metrics: dict,
    output_path: Path,
    title: str = "SNOMED CT Entity Linking Evaluation Report"
):
    """Generate HTML report."""

    # Compute additional metrics
    span_metrics = compute_span_metrics(pred_df, gt_df)
    concept_metrics = compute_concept_metrics(pred_df, gt_df)
    error_examples = get_error_examples(pred_df, gt_df, notes_df)

    # Combine all metrics
    all_metrics = {**metrics, **span_metrics, **concept_metrics}

    # Get note-level stats
    pred_notes = pred_df['note_id'].nunique()
    gt_notes = gt_df['note_id'].nunique()

    # Generate HTML
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <style>
        * {{ box-sizing: border-box; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif;
            line-height: 1.6;
            color: #333;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background: #f5f5f5;
        }}
        h1, h2, h3 {{ color: #2c3e50; }}
        h1 {{ border-bottom: 3px solid #3498db; padding-bottom: 10px; }}
        .card {{
            background: white;
            border-radius: 8px;
            padding: 20px;
            margin: 20px 0;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .metrics-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
        }}
        .metric-box {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 20px;
            border-radius: 8px;
            text-align: center;
        }}
        .metric-box.green {{ background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%); }}
        .metric-box.orange {{ background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); }}
        .metric-box.blue {{ background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%); }}
        .metric-value {{ font-size: 2em; font-weight: bold; }}
        .metric-label {{ font-size: 0.9em; opacity: 0.9; }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 15px 0;
        }}
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }}
        th {{ background: #3498db; color: white; }}
        tr:hover {{ background: #f5f5f5; }}
        .error-fn {{ background: #ffe6e6; }}
        .error-fp {{ background: #fff3e6; }}
        .tag {{
            display: inline-block;
            padding: 2px 8px;
            border-radius: 4px;
            font-size: 0.8em;
            font-weight: bold;
        }}
        .tag-fn {{ background: #e74c3c; color: white; }}
        .tag-fp {{ background: #e67e22; color: white; }}
        .summary-bar {{
            display: flex;
            gap: 20px;
            flex-wrap: wrap;
            margin-bottom: 20px;
        }}
        .summary-item {{
            background: white;
            padding: 10px 20px;
            border-radius: 20px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .timestamp {{ color: #7f8c8d; font-size: 0.9em; }}
        .progress-bar {{
            background: #ecf0f1;
            border-radius: 10px;
            overflow: hidden;
            height: 20px;
            margin: 10px 0;
        }}
        .progress-fill {{
            height: 100%;
            background: linear-gradient(90deg, #3498db, #2ecc71);
            transition: width 0.3s;
        }}
    </style>
</head>
<body>
    <h1>{title}</h1>
    <p class="timestamp">Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>

    <div class="summary-bar">
        <div class="summary-item"><strong>Predictions:</strong> {len(pred_df):,}</div>
        <div class="summary-item"><strong>Ground Truth:</strong> {len(gt_df):,}</div>
        <div class="summary-item"><strong>Notes (pred):</strong> {pred_notes}</div>
        <div class="summary-item"><strong>Notes (GT):</strong> {gt_notes}</div>
    </div>

    <div class="card">
        <h2>Key Metrics</h2>
        <div class="metrics-grid">
            <div class="metric-box green">
                <div class="metric-value">{all_metrics.get('span_precision', 0):.1%}</div>
                <div class="metric-label">Span Precision</div>
            </div>
            <div class="metric-box blue">
                <div class="metric-value">{all_metrics.get('span_recall', 0):.1%}</div>
                <div class="metric-label">Span Recall</div>
            </div>
            <div class="metric-box">
                <div class="metric-value">{all_metrics.get('span_f1', 0):.1%}</div>
                <div class="metric-label">Span F1</div>
            </div>
            <div class="metric-box orange">
                <div class="metric-value">{all_metrics.get('concept_coverage', 0):.1%}</div>
                <div class="metric-label">Concept Coverage</div>
            </div>
        </div>
    </div>

    <div class="card">
        <h2>Detailed Metrics</h2>
        <table>
            <tr><th>Metric</th><th>Value</th></tr>
            <tr><td>True Positives (exact span match)</td><td>{all_metrics.get('span_tp', 0):,}</td></tr>
            <tr><td>False Positives (extra predictions)</td><td>{all_metrics.get('span_fp', 0):,}</td></tr>
            <tr><td>False Negatives (missed entities)</td><td>{all_metrics.get('span_fn', 0):,}</td></tr>
            <tr><td>Unique Predicted Concepts</td><td>{all_metrics.get('unique_pred_concepts', 0):,}</td></tr>
            <tr><td>Unique Ground Truth Concepts</td><td>{all_metrics.get('unique_gt_concepts', 0):,}</td></tr>
            <tr><td>Concept Overlap</td><td>{all_metrics.get('concept_overlap', 0):,}</td></tr>
        </table>
    </div>

    <div class="card">
        <h2>Recall Progress</h2>
        <p>Entities detected: {len(pred_df):,} / {len(gt_df):,}</p>
        <div class="progress-bar">
            <div class="progress-fill" style="width: {min(100, 100*len(pred_df)/max(1,len(gt_df))):.1f}%"></div>
        </div>
    </div>

    <div class="card">
        <h2>Error Analysis (Sample)</h2>
        <table>
            <tr>
                <th>Type</th>
                <th>Note ID</th>
                <th>Span</th>
                <th>Mention</th>
                <th>GT Concept</th>
                <th>Pred Concept</th>
            </tr>
"""

    for ex in error_examples[:20]:
        error_class = 'error-fn' if 'Negative' in ex['type'] else 'error-fp'
        tag_class = 'tag-fn' if 'Negative' in ex['type'] else 'tag-fp'
        tag_text = 'FN' if 'Negative' in ex['type'] else 'FP'

        html += f"""            <tr class="{error_class}">
                <td><span class="tag {tag_class}">{tag_text}</span></td>
                <td>{ex['note_id'][:15]}...</td>
                <td>[{ex['start']}-{ex['end']}]</td>
                <td>{ex['mention']}</td>
                <td>{ex['gt_concept']}</td>
                <td>{ex['pred_concept']}</td>
            </tr>
"""

    html += """        </table>
    </div>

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

    <div class="card">
        <h2>Recommendations</h2>
        <ul>
"""

    # Add dynamic recommendations based on metrics
    if all_metrics.get('span_recall', 0) < 0.5:
        html += "            <li><strong>Low Recall:</strong> Consider fine-tuning the mention detection model or lowering the detection threshold.</li>\n"
    if all_metrics.get('span_precision', 0) < 0.5:
        html += "            <li><strong>Low Precision:</strong> Consider raising the detection threshold or adding post-processing filters.</li>\n"
    if all_metrics.get('concept_coverage', 0) < 0.3:
        html += "            <li><strong>Low Concept Coverage:</strong> Index more SNOMED terms or add surface form augmentation.</li>\n"

    html += """        </ul>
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

    # Generate report
    generate_html_report(
        pred_df=pred_df,
        gt_df=gt_df,
        notes_df=notes_df,
        metrics=metrics,
        output_path=Path(args.output),
        title=args.title
    )


if __name__ == '__main__':
    main()
