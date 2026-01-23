#!/usr/bin/env python3
"""
Generate a blacklist of low-precision terms from training data.

Uses the 3rd place formula:
- precision = matches / predictions
- blacklist terms where precision < threshold and predictions > min_preds
"""

import argparse
import json
import pandas as pd
from collections import defaultdict
from pathlib import Path


def compute_iou(s1, e1, s2, e2):
    """Compute IoU between two spans."""
    inter_start = max(s1, s2)
    inter_end = min(e1, e2)
    if inter_end <= inter_start:
        return 0.0
    intersection = inter_end - inter_start
    union = max(e1, e2) - min(s1, s2)
    return intersection / union if union > 0 else 0.0


def has_match(note_id, start, end, gold_spans, iou_threshold=0.5):
    """Check if a prediction matches any gold span."""
    for (gn, gs, ge) in gold_spans:
        if gn == note_id:
            if compute_iou(start, end, gs, ge) >= iou_threshold:
                return True
    return False


def generate_blacklist(
    train_preds_path: str,
    train_gold_path: str,
    precision_threshold: float = 0.15,
    min_predictions: int = 5,
    iou_threshold: float = 0.5,
):
    """
    Generate blacklist from training data.

    Args:
        train_preds_path: Path to training predictions CSV
        train_gold_path: Path to training gold annotations CSV
        precision_threshold: Filter terms with precision below this (default: 0.15)
        min_predictions: Only consider terms with more than this many predictions (default: 5)
        iou_threshold: IoU threshold for matching (default: 0.5)

    Returns:
        dict with:
            - blacklist: set of low-precision terms
            - stats: dict of term -> {preds, matches, precision}
    """
    # Load data
    train_preds = pd.read_csv(train_preds_path, dtype={"note_id": str})
    train_gold = pd.read_csv(train_gold_path, dtype={"note_id": str})

    # Build gold spans set
    gold_spans = set()
    for _, row in train_gold.iterrows():
        gold_spans.add((str(row["note_id"]), int(row["start"]), int(row["end"])))

    # Count predictions and matches per term
    term_stats = defaultdict(lambda: {"preds": 0, "matches": 0})

    for _, row in train_preds.iterrows():
        mention = str(row["mention"]).lower().strip()
        note_id = str(row["note_id"])
        start, end = int(row["start"]), int(row["end"])

        term_stats[mention]["preds"] += 1
        if has_match(note_id, start, end, gold_spans, iou_threshold):
            term_stats[mention]["matches"] += 1

    # Apply formula: precision < threshold and predictions > min_preds
    blacklist = set()
    detailed_stats = {}

    for term, stats in term_stats.items():
        precision = stats["matches"] / stats["preds"] if stats["preds"] > 0 else 0
        detailed_stats[term] = {
            "preds": stats["preds"],
            "matches": stats["matches"],
            "precision": precision,
        }

        if precision < precision_threshold and stats["preds"] > min_predictions:
            blacklist.add(term)

    return {
        "blacklist": blacklist,
        "stats": detailed_stats,
        "params": {
            "precision_threshold": precision_threshold,
            "min_predictions": min_predictions,
            "iou_threshold": iou_threshold,
        }
    }


def main():
    parser = argparse.ArgumentParser(description="Generate blacklist from training data")
    parser.add_argument("--train_preds", required=True, help="Training predictions CSV")
    parser.add_argument("--train_gold", required=True, help="Training gold annotations CSV")
    parser.add_argument("--out", required=True, help="Output JSON file for blacklist")
    parser.add_argument("--precision_threshold", type=float, default=0.15,
                        help="Filter terms with precision below this (default: 0.15)")
    parser.add_argument("--min_predictions", type=int, default=5,
                        help="Only consider terms with more than this many predictions (default: 5)")
    parser.add_argument("--verbose", action="store_true", help="Print detailed stats")
    args = parser.parse_args()

    print(f"Generating blacklist from training data...")
    print(f"  Precision threshold: < {args.precision_threshold:.0%}")
    print(f"  Min predictions: > {args.min_predictions}")

    result = generate_blacklist(
        args.train_preds,
        args.train_gold,
        precision_threshold=args.precision_threshold,
        min_predictions=args.min_predictions,
    )

    blacklist = result["blacklist"]
    stats = result["stats"]

    # Calculate total FPs that would be removed
    total_fps = sum(
        stats[term]["preds"] - stats[term]["matches"]
        for term in blacklist
    )
    total_preds = sum(stats[term]["preds"] for term in blacklist)

    print(f"\nResults:")
    print(f"  Total terms in blacklist: {len(blacklist)}")
    print(f"  Total predictions covered: {total_preds}")
    print(f"  Total FPs that would be removed: {total_fps}")

    if args.verbose:
        print("\n--- Top 50 blacklisted terms by prediction count ---")
        sorted_terms = sorted(
            [(t, stats[t]) for t in blacklist],
            key=lambda x: -x[1]["preds"]
        )[:50]
        for term, s in sorted_terms:
            print(f"  {term:30s}: {s['preds']:5d} preds, {s['matches']:4d} matches, {s['precision']:.1%} precision")

    # Save blacklist
    output = {
        "blacklist": sorted(list(blacklist)),
        "params": result["params"],
        "summary": {
            "total_terms": len(blacklist),
            "total_predictions": total_preds,
            "total_fps": total_fps,
        }
    }

    with open(args.out, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\nBlacklist saved to: {args.out}")


if __name__ == "__main__":
    main()
