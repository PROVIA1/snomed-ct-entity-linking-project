"""
What-if scenario analysis for entity linking evaluation.

This script explores hypothetical improvements to understand the upper bounds
of performance given current predictions.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import typer
from tqdm import tqdm
from evaluation import iou_per_class, macro_iou


def compute_span_iou(span1_start, span1_end, span2_start, span2_end) -> float:
    """Compute character-level IOU between two spans."""
    intersection_start = max(span1_start, span2_start)
    intersection_end = min(span1_end, span2_end)
    intersection = max(0, intersection_end - intersection_start)

    union_start = min(span1_start, span2_start)
    union_end = max(span1_end, span2_end)
    union = union_end - union_start

    return intersection / union if union > 0 else 0.0


def scenario_perfect_linking(
    user_annotations: pd.DataFrame,
    target_annotations: pd.DataFrame,
    iou_threshold: float = 0.5
) -> pd.DataFrame:
    """
    Scenario: Perfect concept linking given current spans.

    For each predicted span, assign the best matching GT concept (if overlap exists).
    This shows the upper bound of performance if we could perfectly link concepts
    while keeping the same detected spans.

    Args:
        user_annotations: Current predictions
        target_annotations: Ground truth
        iou_threshold: Minimum IOU to consider a match

    Returns:
        Modified predictions with optimal concept assignments
    """
    # Create a copy to modify
    improved = user_annotations.copy()

    # For each prediction, find best matching GT span and assign its concept
    for idx, pred_row in tqdm(improved.iterrows(), total=len(improved), desc="Perfect linking"):
        # Find GT spans in same document
        doc_gts = target_annotations[target_annotations.note_id == pred_row.note_id]

        best_iou = 0.0
        best_concept = None

        # Find GT span with highest overlap
        for _, gt_row in doc_gts.iterrows():
            iou = compute_span_iou(
                pred_row.start, pred_row.end,
                gt_row.start, gt_row.end
            )
            if iou > best_iou:
                best_iou = iou
                best_concept = gt_row.concept_id

        # If we found a good match, assign that concept
        if best_iou >= iou_threshold and best_concept is not None:
            improved.at[idx, 'concept_id'] = best_concept

    return improved


def scenario_no_hallucinations(
    user_annotations: pd.DataFrame,
    target_annotations: pd.DataFrame,
    iou_threshold: float = 0.1
) -> pd.DataFrame:
    """
    Scenario: Remove all hallucinated predictions (no GT overlap).

    Keep only predictions that have at least some overlap with GT spans.
    This shows the impact of false positives.

    Args:
        user_annotations: Current predictions
        target_annotations: Ground truth
        iou_threshold: Minimum IOU to keep a prediction (default very low)

    Returns:
        Filtered predictions without hallucinations
    """
    # Create a copy
    improved = user_annotations.copy()
    keep_indices = []

    # For each prediction, check if it overlaps with any GT
    for idx, pred_row in tqdm(improved.iterrows(), total=len(improved), desc="Removing hallucinations"):
        doc_gts = target_annotations[target_annotations.note_id == pred_row.note_id]

        has_overlap = False
        for _, gt_row in doc_gts.iterrows():
            iou = compute_span_iou(
                pred_row.start, pred_row.end,
                gt_row.start, gt_row.end
            )
            if iou >= iou_threshold:
                has_overlap = True
                break

        if has_overlap:
            keep_indices.append(idx)

    return improved.loc[keep_indices].reset_index(drop=True)


def scenario_perfect_linking_no_hallucinations(
    user_annotations: pd.DataFrame,
    target_annotations: pd.DataFrame,
    iou_threshold: float = 0.5
) -> pd.DataFrame:
    """
    Scenario: Perfect linking + no hallucinations.

    Combines both improvements: optimal concept assignment and removal of
    predictions without GT overlap.

    Args:
        user_annotations: Current predictions
        target_annotations: Ground truth
        iou_threshold: Minimum IOU threshold

    Returns:
        Improved predictions
    """
    # First apply perfect linking
    improved = scenario_perfect_linking(user_annotations, target_annotations, iou_threshold)

    # Then remove hallucinations
    improved = scenario_no_hallucinations(improved, target_annotations, iou_threshold=0.1)

    return improved


def print_comparison(
    baseline_macro: float,
    baseline_ious: list,
    scenario_name: str,
    scenario_macro: float,
    scenario_ious: list
):
    """Print comparison between baseline and scenario."""
    print(f"\n{'=' * 80}")
    print(f"SCENARIO: {scenario_name}")
    print('=' * 80)
    print()

    # Calculate improvements
    macro_improvement = scenario_macro - baseline_macro
    macro_pct_change = (macro_improvement / baseline_macro * 100) if baseline_macro > 0 else 0

    # Per-class statistics
    baseline_zeros = sum(1 for iou in baseline_ious if iou == 0.0)
    baseline_ones = sum(1 for iou in baseline_ious if iou == 1.0)
    scenario_zeros = sum(1 for iou in scenario_ious if iou == 0.0)
    scenario_ones = sum(1 for iou in scenario_ious if iou == 1.0)

    print(f"Macro IOU:")
    print(f"  Baseline:  {baseline_macro:.4f}")
    print(f"  Scenario:  {scenario_macro:.4f}")
    print(f"  Change:    {macro_improvement:+.4f} ({macro_pct_change:+.2f}%)")
    print()

    print(f"Class-level distribution (out of {len(baseline_ious)} concepts):")
    print(f"  Perfect (IOU = 1.0):")
    print(f"    Baseline:  {baseline_ones:5d} ({baseline_ones/len(baseline_ious)*100:5.2f}%)")
    print(f"    Scenario:  {scenario_ones:5d} ({scenario_ones/len(scenario_ious)*100:5.2f}%)")
    print(f"    Change:    {scenario_ones - baseline_ones:+5d}")
    print()
    print(f"  Zero (IOU = 0.0):")
    print(f"    Baseline:  {baseline_zeros:5d} ({baseline_zeros/len(baseline_ious)*100:5.2f}%)")
    print(f"    Scenario:  {scenario_zeros:5d} ({scenario_zeros/len(scenario_ious)*100:5.2f}%)")
    print(f"    Change:    {scenario_zeros - baseline_zeros:+5d}")
    print()

    # Non-zero statistics
    baseline_nonzero = [iou for iou in baseline_ious if iou > 0.0]
    scenario_nonzero = [iou for iou in scenario_ious if iou > 0.0]

    if baseline_nonzero and scenario_nonzero:
        print(f"Non-zero classes only:")
        print(f"  Median IOU:")
        print(f"    Baseline:  {np.median(baseline_nonzero):.4f}")
        print(f"    Scenario:  {np.median(scenario_nonzero):.4f}")
        print(f"  Mean IOU:")
        print(f"    Baseline:  {np.mean(baseline_nonzero):.4f}")
        print(f"    Scenario:  {np.mean(scenario_nonzero):.4f}")
        print()

    # Interpretation
    print("Interpretation:")
    if macro_pct_change > 10:
        print(f"  - This scenario shows SIGNIFICANT potential gain ({macro_pct_change:.1f}%)")
        print(f"  - Improving this aspect should be a priority")
    elif macro_pct_change > 2:
        print(f"  - This scenario shows MODERATE potential gain ({macro_pct_change:.1f}%)")
        print(f"  - Some improvement possible in this area")
    else:
        print(f"  - This scenario shows MINIMAL potential gain ({macro_pct_change:.1f}%)")
        print(f"  - This aspect is not the main bottleneck")


def main(
    user_annotations_path: Path,
    target_annotations_path: Path,
    iou_threshold: float = typer.Option(0.5, "--iou-threshold", help="IOU threshold for matching"),
):
    """
    Analyze what-if scenarios to understand performance upper bounds.

    Args:
        user_annotations_path: Path to predictions CSV
        target_annotations_path: Path to ground truth CSV
        iou_threshold: IOU threshold for span matching
    """
    print("=" * 80)
    print("WHAT-IF SCENARIO ANALYSIS")
    print("=" * 80)
    print()
    print(f"Predictions: {user_annotations_path}")
    print(f"Ground truth: {target_annotations_path}")
    print(f"IOU threshold: {iou_threshold}")
    print()

    # Load data
    user_annotations = pd.read_csv(user_annotations_path)
    target_annotations = pd.read_csv(target_annotations_path)

    print(f"Loaded {len(user_annotations)} predictions and {len(target_annotations)} GT annotations")
    print()

    # Calculate baseline
    print("=" * 80)
    print("BASELINE (Current Performance)")
    print("=" * 80)
    print()

    baseline_ious = iou_per_class(user_annotations, target_annotations)
    baseline_macro = macro_iou(user_annotations, target_annotations)

    baseline_zeros = sum(1 for iou in baseline_ious if iou == 0.0)
    baseline_ones = sum(1 for iou in baseline_ious if iou == 1.0)

    print(f"Total unique concepts: {len(baseline_ious)}")
    print(f"Macro IOU: {baseline_macro:.4f}")
    print(f"Perfect classes (IOU = 1.0): {baseline_ones} ({baseline_ones/len(baseline_ious)*100:.2f}%)")
    print(f"Zero classes (IOU = 0.0): {baseline_zeros} ({baseline_zeros/len(baseline_ious)*100:.2f}%)")
    print()

    # Scenario 1: Perfect linking
    print("\nRunning Scenario 1: Perfect concept linking...")
    improved_linking = scenario_perfect_linking(
        user_annotations, target_annotations, iou_threshold
    )
    scenario1_ious = iou_per_class(improved_linking, target_annotations)
    scenario1_macro = macro_iou(improved_linking, target_annotations)

    print_comparison(
        baseline_macro, baseline_ious,
        "Perfect Concept Linking (spans unchanged)",
        scenario1_macro, scenario1_ious
    )

    # Scenario 2: No hallucinations
    print("\nRunning Scenario 2: Remove hallucinations...")
    improved_no_halluc = scenario_no_hallucinations(
        user_annotations, target_annotations, iou_threshold=0.1
    )
    print(f"  Removed {len(user_annotations) - len(improved_no_halluc)} hallucinated predictions")
    scenario2_ious = iou_per_class(improved_no_halluc, target_annotations)
    scenario2_macro = macro_iou(improved_no_halluc, target_annotations)

    print_comparison(
        baseline_macro, baseline_ious,
        "No Hallucinations (remove false positives)",
        scenario2_macro, scenario2_ious
    )

    # Scenario 3: Both improvements
    print("\nRunning Scenario 3: Perfect linking + no hallucinations...")
    improved_both = scenario_perfect_linking_no_hallucinations(
        user_annotations, target_annotations, iou_threshold
    )
    print(f"  Final predictions: {len(improved_both)} (from {len(user_annotations)} baseline)")
    scenario3_ious = iou_per_class(improved_both, target_annotations)
    scenario3_macro = macro_iou(improved_both, target_annotations)

    print_comparison(
        baseline_macro, baseline_ious,
        "Perfect Linking + No Hallucinations (combined)",
        scenario3_macro, scenario3_ious
    )

    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY: Potential Improvements")
    print("=" * 80)
    print()
    print(f"Baseline macro IOU:                    {baseline_macro:.4f}")
    print(f"  + Perfect linking:                   {scenario1_macro:.4f} ({scenario1_macro - baseline_macro:+.4f})")
    print(f"  + No hallucinations:                 {scenario2_macro:.4f} ({scenario2_macro - baseline_macro:+.4f})")
    print(f"  + Both improvements:                 {scenario3_macro:.4f} ({scenario3_macro - baseline_macro:+.4f})")
    print()

    max_possible_gain = scenario3_macro - baseline_macro
    linking_gain = scenario1_macro - baseline_macro
    halluc_gain = scenario2_macro - baseline_macro

    print("Breakdown of potential gains:")
    if max_possible_gain > 0:
        linking_pct = (linking_gain / max_possible_gain * 100) if max_possible_gain > 0 else 0
        halluc_pct = (halluc_gain / max_possible_gain * 100) if max_possible_gain > 0 else 0
        print(f"  Linking improvement:        {linking_pct:.1f}% of max possible gain")
        print(f"  Hallucination removal:      {halluc_pct:.1f}% of max possible gain")
    print()

    print("Recommendations:")
    if linking_gain > halluc_gain * 1.5:
        print("  - PRIMARY FOCUS: Improve concept linking (wrong concept assignments)")
        print("  - Focus on improving the concept disambiguation/linking stage")
    elif halluc_gain > linking_gain * 1.5:
        print("  - PRIMARY FOCUS: Reduce false positives (hallucinated predictions)")
        print("  - Focus on improving precision / reducing over-prediction")
    else:
        print("  - BALANCED FOCUS: Both linking and precision need improvement")

    # Note about detection
    print()
    print("Note: These scenarios keep the predicted spans unchanged.")
    print("      Detection errors (missed/poor spans) are not addressed here.")
    print("      Detection improvements would require additional scenarios.")


if __name__ == "__main__":
    typer.run(main)


# Example usage:
# python research/scripts/evaluation_scenarios.py \
#   research/data/merged_dict_gatortron_krissbert_linked.csv \
#   research/data/test_annotations_cleaned.csv
