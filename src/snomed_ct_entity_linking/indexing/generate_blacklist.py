"""
Generate blacklist of low-precision terms from training data.

Terms that frequently appear as false positives are added to a blacklist
to filter them during inference.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd


def compute_iou(s1: int, e1: int, s2: int, e2: int) -> float:
    """
    Compute Intersection over Union between two spans.

    Args:
        s1, e1: Start and end of first span
        s2, e2: Start and end of second span

    Returns:
        IoU score between 0 and 1
    """
    inter_start = max(s1, s2)
    inter_end = min(e1, e2)
    if inter_end <= inter_start:
        return 0.0
    intersection = inter_end - inter_start
    union = max(e1, e2) - min(s1, s2)
    return intersection / union if union > 0 else 0.0


def has_match(
    note_id: str,
    start: int,
    end: int,
    gold_spans: set[tuple[str, int, int]],
    iou_threshold: float = 0.5,
) -> bool:
    """
    Check if a prediction matches any gold span.

    Args:
        note_id: Document ID
        start: Prediction start
        end: Prediction end
        gold_spans: Set of (note_id, start, end) gold spans
        iou_threshold: Minimum IoU for a match

    Returns:
        True if prediction matches a gold span
    """
    for gn, gs, ge in gold_spans:
        if gn == note_id and compute_iou(start, end, gs, ge) >= iou_threshold:
            return True
    return False


def generate_blacklist(
    predictions_path: str | Path,
    gold_path: str | Path,
    output_path: str | Path,
    precision_threshold: float = 0.15,
    min_predictions: int = 5,
    iou_threshold: float = 0.5,
) -> dict:
    """
    Generate blacklist from training data predictions.

    Uses the formula:
    - precision = matches / predictions
    - blacklist terms where precision < threshold AND predictions > min_preds

    Args:
        predictions_path: Path to predictions CSV (columns: note_id, start, end, mention)
        gold_path: Path to gold annotations CSV (columns: note_id, start, end)
        output_path: Path to output JSON file
        precision_threshold: Blacklist terms with precision below this
        min_predictions: Only consider terms with more than this many predictions
        iou_threshold: IoU threshold for matching

    Returns:
        Dict with blacklist terms and statistics
    """
    predictions_path = Path(predictions_path)
    gold_path = Path(gold_path)
    output_path = Path(output_path)

    print("Generating blacklist from training data...")
    print(f"  Precision threshold: < {precision_threshold:.0%}")
    print(f"  Min predictions: > {min_predictions}")
    print(f"  IoU threshold: {iou_threshold}")

    # Load data
    preds = pd.read_csv(predictions_path, dtype={"note_id": str})
    gold = pd.read_csv(gold_path, dtype={"note_id": str})

    # Build gold spans set
    gold_spans: set[tuple[str, int, int]] = set()
    for _, row in gold.iterrows():
        gold_spans.add((str(row["note_id"]), int(row["start"]), int(row["end"])))

    print(f"  Gold spans: {len(gold_spans):,}")
    print(f"  Predictions: {len(preds):,}")

    # Count predictions and matches per term
    term_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"preds": 0, "matches": 0})

    for _, row in preds.iterrows():
        mention = str(row["mention"]).lower().strip()
        note_id = str(row["note_id"])
        start, end = int(row["start"]), int(row["end"])

        term_stats[mention]["preds"] += 1
        if has_match(note_id, start, end, gold_spans, iou_threshold):
            term_stats[mention]["matches"] += 1

    # Apply formula: precision < threshold AND predictions > min_preds
    blacklist: set[str] = set()
    detailed_stats: dict[str, dict] = {}

    for term, stats in term_stats.items():
        precision = stats["matches"] / stats["preds"] if stats["preds"] > 0 else 0
        detailed_stats[term] = {
            "preds": stats["preds"],
            "matches": stats["matches"],
            "precision": precision,
        }

        if precision < precision_threshold and stats["preds"] > min_predictions:
            blacklist.add(term)

    # Calculate statistics
    total_fps = sum(
        detailed_stats[term]["preds"] - detailed_stats[term]["matches"] for term in blacklist
    )
    total_preds = sum(detailed_stats[term]["preds"] for term in blacklist)

    print("\nResults:")
    print(f"  Total terms in blacklist: {len(blacklist):,}")
    print(f"  Total predictions covered: {total_preds:,}")
    print(f"  Total FPs that would be removed: {total_fps:,}")

    # Build output
    result = {
        "blacklist": sorted(blacklist),
        "params": {
            "precision_threshold": precision_threshold,
            "min_predictions": min_predictions,
            "iou_threshold": iou_threshold,
        },
        "summary": {
            "total_terms": len(blacklist),
            "total_predictions": total_preds,
            "total_fps": total_fps,
        },
    }

    # Save output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"\nBlacklist saved to: {output_path}")

    return result


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Generate blacklist of low-precision terms from training data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  generate-blacklist --predictions train_preds.csv --gold train_gold.csv --output blacklist.json
  generate-blacklist --predictions preds.csv --gold gold.csv --output bl.json --precision-threshold 0.2
""",
    )
    parser.add_argument(
        "--predictions",
        required=True,
        help="Path to training predictions CSV (columns: note_id, start, end, mention)",
    )
    parser.add_argument(
        "--gold",
        required=True,
        help="Path to gold annotations CSV (columns: note_id, start, end)",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output JSON file path",
    )
    parser.add_argument(
        "--precision-threshold",
        type=float,
        default=0.15,
        help="Blacklist terms with precision below this (default: 0.15)",
    )
    parser.add_argument(
        "--min-predictions",
        type=int,
        default=5,
        help="Only consider terms with more than this many predictions (default: 5)",
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.5,
        help="IoU threshold for matching (default: 0.5)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed statistics",
    )

    args = parser.parse_args()

    result = generate_blacklist(
        predictions_path=args.predictions,
        gold_path=args.gold,
        output_path=args.output,
        precision_threshold=args.precision_threshold,
        min_predictions=args.min_predictions,
        iou_threshold=args.iou_threshold,
    )

    if args.verbose and result["blacklist"]:
        print("\n--- Top 20 blacklisted terms by prediction count ---")
        # Load stats for sorting
        preds = pd.read_csv(args.predictions, dtype={"note_id": str})
        term_counts = preds["mention"].str.lower().str.strip().value_counts()
        sorted_terms = sorted(
            result["blacklist"],
            key=lambda t: term_counts.get(t, 0),
            reverse=True,
        )[:20]
        for term in sorted_terms:
            count = term_counts.get(term, 0)
            print(f"  {term:30s}: {count:5d} predictions")


if __name__ == "__main__":
    main()
