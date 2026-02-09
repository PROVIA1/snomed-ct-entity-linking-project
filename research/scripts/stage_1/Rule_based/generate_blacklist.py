#!/usr/bin/env python3
"""
Generate blacklist from training precision.

Computes precision per term on training data and filters out
low-precision terms (default < 50%) from test predictions.
"""

import argparse
import statistics
import pandas as pd
from collections import defaultdict
from tqdm import tqdm


def compute_iou(s1: int, e1: int, s2: int, e2: int) -> float:
    inter = max(0, min(e1, e2) - max(s1, s2))
    union = max(e1, e2) - min(s1, s2)
    return inter / union if union > 0 else 0.0


def main():
    ap = argparse.ArgumentParser(description="Filter predictions by training precision")
    ap.add_argument("--train_pred", required=True, help="Training predictions CSV")
    ap.add_argument("--train_gold", required=True, help="Training gold CSV")
    ap.add_argument("--test_pred", required=True, help="Test predictions CSV")
    ap.add_argument("--out", required=True, help="Output filtered CSV")
    ap.add_argument("--precision_threshold", type=float, default=0.5,
                    help="Remove terms below this precision (default: 0.5)")
    ap.add_argument("--min_occurrences", type=int, default=5,
                    help="Min occurrences to apply filter (default: 5)")
    args = ap.parse_args()

    print("Loading data...")
    train_pred = pd.read_csv(args.train_pred)
    train_gold = pd.read_csv(args.train_gold)
    test_pred = pd.read_csv(args.test_pred)

    text_col = 'text' if 'text' in train_pred.columns else 'mention'

    train_pred['note_id'] = train_pred['note_id'].astype(str)
    train_gold['note_id'] = train_gold['note_id'].astype(str)
    test_pred['note_id'] = test_pred['note_id'].astype(str)

    print(f"Training predictions: {len(train_pred):,}")
    print(f"Training gold: {len(train_gold):,}")
    print(f"Test predictions: {len(test_pred):,}")

    # Build gold lookup
    gold_by_note = defaultdict(list)
    for _, row in train_gold.iterrows():
        nid = str(row['note_id'])
        gold_by_note[nid].append((int(row['start']), int(row['end'])))

    # Compute term stats
    term_stats = defaultdict(lambda: {'tp': 0, 'fp': 0})

    print("\nComputing term precision...")
    for _, row in tqdm(train_pred.iterrows(), total=len(train_pred)):
        nid = str(row['note_id'])
        start = int(row['start'])
        end = int(row['end'])
        term = str(row[text_col]).lower().strip()

        if not term:
            continue

        gold_spans = gold_by_note.get(nid, [])
        is_tp = any(compute_iou(start, end, gs, ge) >= 0.5 for gs, ge in gold_spans)

        if is_tp:
            term_stats[term]['tp'] += 1
        else:
            term_stats[term]['fp'] += 1

    # Build blacklist
    blacklist = set()
    term_precision = {}

    for term, stats in term_stats.items():
        tp = stats['tp']
        fp = stats['fp']
        total = tp + fp

        precision = tp / total if total > 0 else 0
        term_precision[term] = precision

        if total >= args.min_occurrences and precision < args.precision_threshold:
            blacklist.add(term)

    print(f"\nBlacklist size (precision < {args.precision_threshold}): {len(blacklist):,}")

    all_precisions = list(term_precision.values())
    if all_precisions:
        print(f"Precision distribution:")
        print(f"  Min: {min(all_precisions):.3f}")
        print(f"  Max: {max(all_precisions):.3f}")
        print(f"  Mean: {statistics.mean(all_precisions):.3f}")
        print(f"  Median: {statistics.median(all_precisions):.3f}")

    # Filter test predictions
    test_text_col = 'text' if 'text' in test_pred.columns else 'mention'

    kept_rows = []
    removed_count = 0

    for _, row in test_pred.iterrows():
        term = str(row[test_text_col]).lower().strip()
        if term in blacklist:
            removed_count += 1
        else:
            kept_rows.append(row.to_dict())

    filtered = pd.DataFrame(kept_rows)
    filtered.to_csv(args.out, index=False)

    print(f"\nTest predictions:")
    print(f"  Input: {len(test_pred):,}")
    print(f"  Removed: {removed_count:,}")
    print(f"  Output: {len(filtered):,}")
    print(f"\nSaved to: {args.out}")

    # Show blacklisted terms
    print("\nTop blacklisted terms (by frequency):")
    examples = sorted(
        [(t, term_stats[t]['tp'], term_stats[t]['fp']) for t in blacklist],
        key=lambda x: -(x[1] + x[2])
    )[:20]
    for term, tp, fp in examples:
        total = tp + fp
        prec = tp / total if total > 0 else 0
        print(f"  '{term}': {prec:.1%} ({tp}/{total})")


if __name__ == "__main__":
    main()
