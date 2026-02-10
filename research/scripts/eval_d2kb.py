"""
D2KB (Disambiguation to Knowledge Base) Evaluation

Evaluates concept linking quality for perfectly detected mentions only.
This metric isolates disambiguation performance by only considering predictions
where the span boundaries exactly match the ground truth.

Metric:
- Micro-Precision: Fraction of perfectly detected mentions that were correctly linked
"""

from pathlib import Path
import pandas as pd
import typer
from typing import Tuple


def evaluate_d2kb(
    user_annotations: pd.DataFrame,
    target_annotations: pd.DataFrame
) -> Tuple[float, int, int]:
    """
    Calculate D2KB micro-precision for perfectly detected mentions.

    Args:
        user_annotations: Predictions DataFrame
        target_annotations: Ground truth DataFrame

    Returns:
        Tuple of (micro_precision, num_correct, num_perfect_detections)
    """
    # Track correctly linked mentions
    num_correct = 0
    num_perfect_detections = 0

    # For each GT annotation, find exact span match in predictions
    for _, gt_row in target_annotations.iterrows():
        # Find predictions in same document with exact span match
        doc_preds = user_annotations[
            (user_annotations.note_id == gt_row.note_id) &
            (user_annotations.start == gt_row.start) &
            (user_annotations.end == gt_row.end)
        ]

        # If we found an exact span match, this is a perfect detection
        if len(doc_preds) > 0:
            num_perfect_detections += 1

            # Check if any of the exact matches has the correct concept
            # (there should typically be only one, but handle multiple just in case)
            if any(doc_preds.concept_id == gt_row.concept_id):
                num_correct += 1

    # Calculate micro-precision
    micro_precision = num_correct / num_perfect_detections if num_perfect_detections > 0 else 0.0

    return micro_precision, num_correct, num_perfect_detections


def main(
    user_annotations_path: Path,
    target_annotations_path: Path,
):
    """
    Evaluate D2KB (disambiguation-only) performance.

    Args:
        user_annotations_path: Path to predictions CSV
        target_annotations_path: Path to ground truth CSV
    """
    print("=" * 80)
    print("D2KB (DISAMBIGUATION TO KNOWLEDGE BASE) EVALUATION")
    print("=" * 80)
    print()
    print(f"Predictions: {user_annotations_path}")
    print(f"Ground truth: {target_annotations_path}")
    print()

    # Load data
    user_annotations = pd.read_csv(user_annotations_path)
    target_annotations = pd.read_csv(target_annotations_path)

    print(f"Loaded {len(user_annotations)} predictions and {len(target_annotations)} GT annotations")
    print()

    # Calculate D2KB metric
    micro_precision, num_correct, num_perfect_detections = evaluate_d2kb(
        user_annotations, target_annotations
    )

    # Print results
    print("=" * 80)
    print("RESULTS")
    print("=" * 80)
    print()
    print(f"Total GT annotations:              {len(target_annotations)}")
    print(f"Perfect detections (exact spans):  {num_perfect_detections}")
    print(f"Correctly linked:                  {num_correct}")
    print()
    print(f"Detection rate:                    {num_perfect_detections/len(target_annotations)*100:.2f}%")
    print(f"  (Fraction of GT with exact span match in predictions)")
    print()
    print(f"D2KB Micro-Precision:              {micro_precision:.4f}")
    print(f"  (Fraction of perfectly detected mentions that were correctly linked)")
    print()

    # Interpretation
    print("=" * 80)
    print("INTERPRETATION")
    print("=" * 80)
    print()
    print("D2KB Micro-Precision measures disambiguation quality for perfectly detected mentions.")
    print("This metric isolates linking performance by only evaluating mentions where the")
    print("span boundaries exactly match the ground truth.")
    print()

    if micro_precision >= 0.9:
        print("Result: EXCELLENT disambiguation performance")
    elif micro_precision >= 0.7:
        print("Result: GOOD disambiguation performance")
    elif micro_precision >= 0.5:
        print("Result: MODERATE disambiguation performance - significant room for improvement")
    else:
        print("Result: POOR disambiguation performance - major linking issues")
    print()

    if num_perfect_detections < len(target_annotations) * 0.5:
        print("NOTE: Less than 50% of mentions have perfect span detection.")
        print("      The detection/boundary identification stage needs significant improvement.")
        print("      Consider using eval_a2kb.py for end-to-end evaluation.")


if __name__ == "__main__":
    typer.run(main)


# Example usage:
# python research/scripts/eval_d2kb.py \
#   research/data/merged_dict_gatortron_krissbert_linked.csv \
#   research/data/test_annotations_cleaned.csv
