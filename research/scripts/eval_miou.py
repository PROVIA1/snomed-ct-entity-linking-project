#!/usr/bin/env python3
"""
eval_miou.py

Evaluates macro-averaged character IoU for SNOMED concept linking predictions.
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import pandas as pd

from research.scripts.evaluation import macro_iou


def get_score_column(df: pd.DataFrame) -> str | None:
    """Detect the score column name in the dataframe."""
    if "score" in df.columns:
        return "score"
    elif "concept_score" in df.columns:
        return "concept_score"
    return None


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate macro-averaged character IoU for concept linking"
    )
    parser.add_argument("--pred", required=True, help="Predictions CSV path")
    parser.add_argument("--gold", required=True, help="Gold annotations CSV path")
    parser.add_argument(
        "--score-threshold",
        type=float,
        default=None,
        help="Filter predictions by minimum linking score (e.g., 0.95, 0.98, 0.99)",
    )
    parser.add_argument(
        "--thresholds",
        action="store_true",
        help="Evaluate with multiple thresholds (0.95, 0.98, 0.99)",
    )
    args = parser.parse_args()

    pred = pd.read_csv(args.pred)
    gold = pd.read_csv(args.gold)

    orig_len = len(pred)
    score_col = get_score_column(pred)

    print("=" * 50)
    print("MACRO-AVERAGED CHARACTER IoU EVALUATION")
    print("=" * 50)
    print(f"\nPredictions: {args.pred}")
    print(f"Gold: {args.gold}")
    print(f"Score column: {score_col}")
    print(f"Total predictions: {orig_len:,}")

    if args.thresholds:
        if score_col is None:
            raise ValueError(
                "--thresholds specified but no score column found in predictions"
            )
        thresholds = [None, 0.95, 0.98, 0.99]
        print(f"\n{'Threshold':<12} {'Predictions':<20} {'mIoU':<10}")
        print("-" * 45)
        for thresh in thresholds:
            if thresh is None:
                filtered = pred
                thresh_str = "None"
            else:
                filtered = pred[pred[score_col] >= thresh]
                thresh_str = f">= {thresh}"
            iou = macro_iou(filtered, gold)
            print(f"{thresh_str:<12} {len(filtered):>6,}/{orig_len:,}".ljust(32) + f" {iou:.4f}")
    else:
        # Filter by score threshold if specified
        if args.score_threshold is not None:
            if score_col is None:
                raise ValueError(
                    "--score-threshold specified but no score column found in predictions"
                )
            pred = pred[pred[score_col] >= args.score_threshold].copy()
            print(f"\nScore threshold: >= {args.score_threshold}")
            print(f"Predictions kept: {len(pred):,}/{orig_len:,}")

        iou = macro_iou(pred, gold)
        print(f"\nmIoU: {iou:.4f}")


if __name__ == "__main__":
    main()
