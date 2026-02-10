from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sympy import python
import typer
from collections import defaultdict


def analyze_zero_iou_reasons(
    user_annotations: pd.DataFrame,
    target_annotations: pd.DataFrame
) -> Dict[str, any]:
    """
    Categorize reasons why concept-level IOUs are zero.

    Categories:
    1. In GT only: Concept in ground truth but not in predictions
    2. In predictions only: Concept in predictions but not in ground truth
    3. No overlap: Concept in both, but spans don't overlap at character level
    4. Partial overlap: 0 < IOU < 1 (some character overlap)
    5. Perfect match: IOU = 1.0 (complete character overlap)
    """
    # Get mapping from note_id to index in array
    docs = np.unique(np.concatenate([user_annotations.note_id, target_annotations.note_id]))
    doc_index_mapping = dict(zip(docs, range(len(docs))))

    # Identify union of categories in GT and PRED
    cats = np.unique(np.concatenate([user_annotations.concept_id, target_annotations.concept_id]))
    gt_cats = set(target_annotations.concept_id.unique())
    pred_cats = set(user_annotations.concept_id.unique())

    # Find max character index in GT or PRED
    max_end = np.max(np.concatenate([user_annotations.end, target_annotations.end]))

    # Populate matrices for keeping track of character class categorization
    def populate_char_mtx(n_rows, n_cols, annot_df):
        mtx = sp.lil_array((n_rows, n_cols), dtype=np.uint64)
        for row in annot_df.itertuples():
            doc_index = doc_index_mapping[row.note_id]
            mtx[doc_index, row.start : row.end] = row.concept_id  # noqa: E203
        return mtx.tocsr()

    gt_mtx = populate_char_mtx(docs.shape[0], max_end, target_annotations)
    pred_mtx = populate_char_mtx(docs.shape[0], max_end, user_annotations)

    # Calculate frequency of each concept in GT
    gt_freq = target_annotations.concept_id.value_counts().to_dict()
    pred_freq = user_annotations.concept_id.value_counts().to_dict()

    # Store IOUs and examples for each category
    results = {
        'in_gt_only': {'concepts': [], 'gt_freq': [], 'examples': []},
        'in_pred_only': {'concepts': [], 'pred_freq': [], 'examples': []},
        'no_overlap': {'concepts': [], 'gt_freq': [], 'pred_freq': [], 'iou': [], 'examples': []},
        'partial_overlap': {'concepts': [], 'gt_freq': [], 'pred_freq': [], 'iou': [], 'examples': []},
        'perfect_match': {'concepts': [], 'gt_freq': [], 'pred_freq': [], 'examples': []},
    }

    for cat in cats:
        gt_cat = gt_mtx == cat
        pred_cat = pred_mtx == cat

        # Calculate IOU
        intersection = gt_cat * pred_cat
        union = gt_cat + pred_cat
        iou = intersection.sum() / union.sum() if union.sum() > 0 else 0.0

        # Categorize
        if cat not in pred_cats:
            # In GT only (not predicted)
            results['in_gt_only']['concepts'].append(cat)
            results['in_gt_only']['gt_freq'].append(gt_freq.get(cat, 0))
            # Get example
            example = target_annotations[target_annotations.concept_id == cat].head(1)
            results['in_gt_only']['examples'].append(example)

        elif cat not in gt_cats:
            # In predictions only (not in GT)
            results['in_pred_only']['concepts'].append(cat)
            results['in_pred_only']['pred_freq'].append(pred_freq.get(cat, 0))
            # Get example
            example = user_annotations[user_annotations.concept_id == cat].head(1)
            results['in_pred_only']['examples'].append(example)

        elif iou == 0.0:
            # No overlap (both have concept but spans don't overlap)
            results['no_overlap']['concepts'].append(cat)
            results['no_overlap']['gt_freq'].append(gt_freq.get(cat, 0))
            results['no_overlap']['pred_freq'].append(pred_freq.get(cat, 0))
            results['no_overlap']['iou'].append(iou)
            # Get examples from both
            gt_example = target_annotations[target_annotations.concept_id == cat].head(1)
            pred_example = user_annotations[user_annotations.concept_id == cat].head(1)
            results['no_overlap']['examples'].append({
                'gt': gt_example,
                'pred': pred_example
            })

        elif iou == 1.0:
            # Perfect match
            results['perfect_match']['concepts'].append(cat)
            results['perfect_match']['gt_freq'].append(gt_freq.get(cat, 0))
            results['perfect_match']['pred_freq'].append(pred_freq.get(cat, 0))
            example = target_annotations[target_annotations.concept_id == cat].head(1)
            results['perfect_match']['examples'].append(example)

        else:
            # Partial overlap (0 < IOU < 1)
            results['partial_overlap']['concepts'].append(cat)
            results['partial_overlap']['gt_freq'].append(gt_freq.get(cat, 0))
            results['partial_overlap']['pred_freq'].append(pred_freq.get(cat, 0))
            results['partial_overlap']['iou'].append(iou)
            # Get examples from both
            gt_example = target_annotations[target_annotations.concept_id == cat].head(1)
            pred_example = user_annotations[user_annotations.concept_id == cat].head(1)
            results['partial_overlap']['examples'].append({
                'gt': gt_example,
                'pred': pred_example
            })

    return results, len(cats)


def print_summary(results: Dict, total_concepts: int):
    """Print summary statistics of the analysis."""

    print("=" * 80)
    print("CONCEPT-LEVEL IOU FAILURE ANALYSIS")
    print("=" * 80)
    print()

    n_gt_only = len(results['in_gt_only']['concepts'])
    n_pred_only = len(results['in_pred_only']['concepts'])
    n_no_overlap = len(results['no_overlap']['concepts'])
    n_partial = len(results['partial_overlap']['concepts'])
    n_perfect = len(results['perfect_match']['concepts'])

    print(f"Total unique concepts: {total_concepts}")
    print()
    print(f"1. Perfect match (IOU = 1.0):          {n_perfect:5d} ({n_perfect/total_concepts*100:5.2f}%)")
    print(f"2. Partial overlap (0 < IOU < 1):     {n_partial:5d} ({n_partial/total_concepts*100:5.2f}%)")
    print(f"3. In GT only (not predicted):        {n_gt_only:5d} ({n_gt_only/total_concepts*100:5.2f}%)")
    print(f"4. In predictions only (not in GT):   {n_pred_only:5d} ({n_pred_only/total_concepts*100:5.2f}%)")
    print(f"5. No overlap (both, zero char IOU):  {n_no_overlap:5d} ({n_no_overlap/total_concepts*100:5.2f}%)")
    print()

    print("=" * 80)
    print("ZERO IOU BREAKDOWN")
    print("=" * 80)
    total_zero = n_gt_only + n_pred_only + n_no_overlap
    print(f"Total concepts with IOU = 0: {total_zero}")
    print()
    if total_zero > 0:
        print(f"  - In GT only:         {n_gt_only:5d} ({n_gt_only/total_zero*100:5.2f}% of zeros)")
        print(f"  - In predictions only: {n_pred_only:5d} ({n_pred_only/total_zero*100:5.2f}% of zeros)")
        print(f"  - No overlap:         {n_no_overlap:5d} ({n_no_overlap/total_zero*100:5.2f}% of zeros)")
    print()


def print_frequency_analysis(results: Dict):
    """Analyze the relationship between concept frequency and failure modes."""

    print("=" * 80)
    print("FREQUENCY ANALYSIS")
    print("=" * 80)
    print()

    # Analyze concepts in GT only by frequency
    if results['in_gt_only']['gt_freq']:
        freqs = results['in_gt_only']['gt_freq']
        print(f"In GT Only (not predicted) (n={len(freqs)}):")
        print(f"  Median GT frequency: {np.median(freqs):.1f}")
        print(f"  Mean GT frequency:   {np.mean(freqs):.2f}")
        print(f"  Concepts appearing once: {sum(1 for f in freqs if f == 1)} ({sum(1 for f in freqs if f == 1)/len(freqs)*100:.1f}%)")
        print(f"  Concepts appearing 2-5 times: {sum(1 for f in freqs if 2 <= f <= 5)} ({sum(1 for f in freqs if 2 <= f <= 5)/len(freqs)*100:.1f}%)")
        print(f"  Concepts appearing 6+ times: {sum(1 for f in freqs if f >= 6)} ({sum(1 for f in freqs if f >= 6)/len(freqs)*100:.1f}%)")
        print()

    # Analyze concepts in predictions only by frequency
    if results['in_pred_only']['pred_freq']:
        freqs = results['in_pred_only']['pred_freq']
        print(f"In Predictions Only (not in GT) (n={len(freqs)}):")
        print(f"  Median prediction frequency: {np.median(freqs):.1f}")
        print(f"  Mean prediction frequency:   {np.mean(freqs):.2f}")
        print(f"  Concepts predicted once: {sum(1 for f in freqs if f == 1)} ({sum(1 for f in freqs if f == 1)/len(freqs)*100:.1f}%)")
        print(f"  Concepts predicted 2-5 times: {sum(1 for f in freqs if 2 <= f <= 5)} ({sum(1 for f in freqs if 2 <= f <= 5)/len(freqs)*100:.1f}%)")
        print(f"  Concepts predicted 6+ times: {sum(1 for f in freqs if f >= 6)} ({sum(1 for f in freqs if f >= 6)/len(freqs)*100:.1f}%)")
        print()

    # Analyze no overlap cases
    if results['no_overlap']['gt_freq']:
        gt_freqs = results['no_overlap']['gt_freq']
        pred_freqs = results['no_overlap']['pred_freq']
        print(f"No Overlap (Zero IOU but in both GT and Pred) (n={len(gt_freqs)}):")
        print(f"  Median GT frequency:   {np.median(gt_freqs):.1f}")
        print(f"  Median Pred frequency: {np.median(pred_freqs):.1f}")
        print(f"  Mean GT frequency:     {np.mean(gt_freqs):.2f}")
        print(f"  Mean Pred frequency:   {np.mean(pred_freqs):.2f}")
        print()

    # Analyze partial overlap cases
    if results['partial_overlap']['iou']:
        ious = results['partial_overlap']['iou']
        gt_freqs = results['partial_overlap']['gt_freq']
        print(f"Partial Overlap (0 < IOU < 1) (n={len(ious)}):")
        print(f"  Median IOU: {np.median(ious):.4f}")
        print(f"  Mean IOU:   {np.mean(ious):.4f}")
        print(f"  Median GT frequency: {np.median(gt_freqs):.1f}")
        print(f"  Mean GT frequency:   {np.mean(gt_freqs):.2f}")
        print()


def print_examples(results: Dict, n_examples: int = 3):
    """Print example annotations for each failure category."""

    print("=" * 80)
    print("EXAMPLE CASES")
    print("=" * 80)
    print()

    # In GT only examples
    if results['in_gt_only']['examples']:
        print(f"IN GT ONLY - Not predicted (showing up to {n_examples} examples):")
        print("-" * 80)
        for i, (example, freq) in enumerate(zip(
            results['in_gt_only']['examples'][:n_examples],
            results['in_gt_only']['gt_freq'][:n_examples]
        )):
            concept_id = example.iloc[0]['concept_id']
            note_id = example.iloc[0]['note_id']
            start = example.iloc[0]['start']
            end = example.iloc[0]['end']
            print(f"  {i+1}. Concept {concept_id} (appears {freq}x in GT)")
            print(f"     Note: {note_id}, Span: [{start}, {end})")
        print()

    # In predictions only examples
    if results['in_pred_only']['examples']:
        print(f"IN PREDICTIONS ONLY - Not in GT (showing up to {n_examples} examples):")
        print("-" * 80)
        for i, (example, freq) in enumerate(zip(
            results['in_pred_only']['examples'][:n_examples],
            results['in_pred_only']['pred_freq'][:n_examples]
        )):
            concept_id = example.iloc[0]['concept_id']
            note_id = example.iloc[0]['note_id']
            start = example.iloc[0]['start']
            end = example.iloc[0]['end']
            print(f"  {i+1}. Concept {concept_id} (predicted {freq}x)")
            print(f"     Note: {note_id}, Span: [{start}, {end})")
        print()

    # No overlap examples
    if results['no_overlap']['examples']:
        print(f"NO OVERLAP - Same concept, different spans (showing up to {n_examples} examples):")
        print("-" * 80)
        for i, (example_pair, gt_freq, pred_freq) in enumerate(zip(
            results['no_overlap']['examples'][:n_examples],
            results['no_overlap']['gt_freq'][:n_examples],
            results['no_overlap']['pred_freq'][:n_examples]
        )):
            gt_ex = example_pair['gt'].iloc[0]
            pred_ex = example_pair['pred'].iloc[0]
            print(f"  {i+1}. Concept {gt_ex['concept_id']} (GT: {gt_freq}x, Pred: {pred_freq}x)")
            print(f"     GT:   Note {gt_ex['note_id']}, Span: [{gt_ex['start']}, {gt_ex['end']})")
            print(f"     Pred: Note {pred_ex['note_id']}, Span: [{pred_ex['start']}, {pred_ex['end']})")
        print()

    # Partial overlap examples
    if results['partial_overlap']['examples']:
        print(f"PARTIAL OVERLAP (showing up to {n_examples} examples):")
        print("-" * 80)
        for i, (example_pair, iou, gt_freq) in enumerate(zip(
            results['partial_overlap']['examples'][:n_examples],
            results['partial_overlap']['iou'][:n_examples],
            results['partial_overlap']['gt_freq'][:n_examples]
        )):
            gt_ex = example_pair['gt'].iloc[0]
            pred_ex = example_pair['pred'].iloc[0]
            print(f"  {i+1}. Concept {gt_ex['concept_id']} (IOU: {iou:.4f}, GT freq: {gt_freq})")
            print(f"     GT:   Note {gt_ex['note_id']}, Span: [{gt_ex['start']}, {gt_ex['end']})")
            print(f"     Pred: Note {pred_ex['note_id']}, Span: [{pred_ex['start']}, {pred_ex['end']})")
        print()


def main(
    user_annotations_path: Path,
    target_annotations_path: Path,
    n_examples: int = 3,
):
    """
    Analyze why concept-level IOUs are zero and categorize failure modes.

    Args:
        user_annotations_path: Path to predictions CSV
        target_annotations_path: Path to ground truth CSV
        n_examples: Number of examples to show for each category
    """
    user_annotations = pd.read_csv(user_annotations_path)
    target_annotations = pd.read_csv(target_annotations_path)

    results, total_concepts = analyze_zero_iou_reasons(user_annotations, target_annotations)

    print_summary(results, total_concepts)
    print_frequency_analysis(results)
    print_examples(results, n_examples)

    # Optional: Create visualizations
    try:
        import matplotlib.pyplot as plt

        # Create a stacked bar chart showing failure categories
        categories = ['Perfect\nMatch', 'Partial\nOverlap', 'In GT\nOnly',
                     'In Pred\nOnly', 'No\nOverlap']
        counts = [
            len(results['perfect_match']['concepts']),
            len(results['partial_overlap']['concepts']),
            len(results['in_gt_only']['concepts']),
            len(results['in_pred_only']['concepts']),
            len(results['no_overlap']['concepts'])
        ]
        colors = ['#2ecc71', '#f39c12', '#e74c3c', '#9b59b6', '#e67e22']

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # Bar chart of failure modes
        bars = ax1.bar(categories, counts, color=colors)
        ax1.set_ylabel('Number of Concepts')
        ax1.set_title('Distribution of IOU Categories')
        ax1.grid(axis='y', alpha=0.3)

        # Add count labels on bars
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}',
                    ha='center', va='bottom')

        # Pie chart of zero IOU breakdown
        zero_categories = ['In GT\nOnly', 'In Pred\nOnly', 'No Overlap']
        zero_counts = [
            len(results['in_gt_only']['concepts']),
            len(results['in_pred_only']['concepts']),
            len(results['no_overlap']['concepts'])
        ]
        if sum(zero_counts) > 0:
            ax2.pie(zero_counts, labels=zero_categories, autopct='%1.1f%%',
                   colors=['#e74c3c', '#9b59b6', '#e67e22'], startangle=90)
            ax2.set_title('Breakdown of Zero IOU Cases')

        plt.tight_layout()
        plt.savefig('evaluation_analysis.png', dpi=150, bbox_inches='tight')
        print(f"\nVisualization saved to: evaluation_analysis.png")
        plt.show()

    except ImportError:
        print("\nNote: matplotlib not available for visualization")


if __name__ == "__main__":
    typer.run(main)


# Example usage:
# python research/scripts/evaluation_analysis.py \
#   research/data/merged_dict_gatortron_krissbert_linked.csv \
#   research/data/test_annotations_cleaned.csv
