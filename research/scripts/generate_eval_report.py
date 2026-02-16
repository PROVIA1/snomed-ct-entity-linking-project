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

import pandas as pd

# Import all utilities from the shared module
from research.scripts.evaluation.report_utils import (
    load_concept_names,
    generate_html_report,
)


def load_metrics_json(path: Path) -> dict:
    """Load metrics from JSON file if it exists."""
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {}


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
    parser.add_argument('--n-examples', type=int, default=200,
                        help='Max examples from first document to show (default: 200)')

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
    concept_names = load_concept_names(args.terms)
    print(f"Loaded {len(concept_names):,} concept names")

    # Load metrics if provided
    metrics = {}
    if args.metrics:
        metrics = load_metrics_json(Path(args.metrics))

    print(f"Context window: {args.context_window} chars | Extended: {args.extended_context} chars")

    # Generate report using shared utility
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
