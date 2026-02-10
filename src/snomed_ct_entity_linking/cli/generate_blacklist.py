"""Generate blacklist of low-precision terms from predictions.

Usage:
    generate-blacklist --predictions predictions.csv --output data/blacklist.json

Generates a blacklist of terms that frequently produce false positives
when compared against gold annotations.
"""

import argparse
import csv
from pathlib import Path

from ..blacklist import generate_blacklist, save_blacklist
from ..config import load_config
from ..data import load_annotations


def load_predictions(path: str | Path) -> list[dict]:
    """Load predictions from CSV file.

    Expects columns: note_id, start, end, text (or mention)
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Predictions file not found: {path}")

    predictions = []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            predictions.append(
                {
                    "note_id": str(row["note_id"]),
                    "start": int(row["start"]),
                    "end": int(row["end"]),
                    "text": row.get("text") or row.get("mention", ""),
                }
            )

    return predictions


def main() -> None:
    """Generate blacklist from predictions vs gold annotations."""
    parser = argparse.ArgumentParser(description="Generate term blacklist")
    parser.add_argument(
        "--predictions",
        required=True,
        help="Path to predictions CSV file",
    )
    parser.add_argument(
        "--output",
        default="data/blacklist.json",
        help="Output path for blacklist JSON (default: data/blacklist.json)",
    )
    parser.add_argument(
        "--precision-threshold",
        type=float,
        default=0.5,
        help="Minimum precision to avoid blacklist (default: 0.5)",
    )
    parser.add_argument(
        "--min-occurrences",
        type=int,
        default=5,
        help="Minimum term occurrences to consider (default: 5)",
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.5,
        help="Minimum IoU for span matching (default: 0.5)",
    )
    args = parser.parse_args()

    config = load_config()

    print("Generating blacklist...")
    print(f"  Predictions: {args.predictions}")
    print(f"  Gold annotations: {config.data.physionet.train_annotations}")

    # Load data
    predictions = load_predictions(args.predictions)
    print(f"  Loaded {len(predictions):,} predictions")

    gold_annotations = load_annotations(config.data.physionet.train_annotations)
    print(f"  Loaded {len(gold_annotations):,} gold annotations")

    # Generate blacklist
    blacklist = generate_blacklist(
        predictions=predictions,
        gold_annotations=gold_annotations,
        precision_threshold=args.precision_threshold,
        min_occurrences=args.min_occurrences,
        iou_threshold=args.iou_threshold,
    )

    print(f"  Generated blacklist with {len(blacklist):,} terms")

    # Save
    output_path = Path(args.output)
    save_blacklist(blacklist, output_path)
    print(f"  Saved to: {output_path}")

    # Show sample
    if blacklist:
        sample = sorted(blacklist)[:10]
        print(f"\n  Sample terms: {sample}")

    print("Done!")


if __name__ == "__main__":
    main()
