"""
A2KB (Annotation to Knowledge Base) Evaluation

Evaluates end-to-end entity linking performance: both mention detection AND concept linking.
Both span boundaries and concept IDs must be correct for a match.

Metrics:
- Micro-F1: F1 score calculated across the entire corpus (all annotations pooled)
- Macro-F1: F1 score averaged across documents
"""

from pathlib import Path
import pandas as pd
import typer
from typing import Tuple, Dict
import numpy as np
from tqdm import tqdm


def evaluate_a2kb_document(
    user_annotations: pd.DataFrame,
    target_annotations: pd.DataFrame,
) -> Tuple[int, int, int]:
    """
    Evaluate A2KB for a single document.

    Uses exact span match for annotation matching (start and end must be identical).

    Args:
        user_annotations: Predictions for one document
        target_annotations: Ground truth for one document

    Returns:
        Tuple of (true_positives, false_positives, false_negatives)
    """
    tp = 0
    fn = 0
    matched_preds = set()

    # For each GT annotation, find exact span match
    for _, gt_row in target_annotations.iterrows():
        found_match = False

        # Find prediction with exact span match
        for pred_idx, pred_row in user_annotations.iterrows():
            # Check for exact span match
            if pred_row.start == gt_row.start and pred_row.end == gt_row.end:
                # Check if concept also matches
                if pred_row.concept_id == gt_row.concept_id:
                    tp += 1
                    matched_preds.add(pred_idx)
                    found_match = True
                    break

        if not found_match:
            fn += 1

    # Count false positives (predictions that didn't correctly match any GT)
    fp = len(user_annotations) - len(matched_preds)

    return tp, fp, fn


def calculate_f1(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    """Calculate precision, recall, and F1 from counts."""
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def evaluate_a2kb(
    user_annotations: pd.DataFrame,
    target_annotations: pd.DataFrame,
) -> Dict[str, float]:
    """
    Calculate A2KB micro and macro F1 scores.

    Uses exact span match for annotation matching (start and end must be identical).

    Args:
        user_annotations: Predictions DataFrame
        target_annotations: Ground truth DataFrame

    Returns:
        Dictionary with micro and macro metrics
    """
    # Micro-F1: aggregate counts across all documents, then calculate F1
    total_tp = 0
    total_fp = 0
    total_fn = 0

    # Document-level Macro-F1: calculate F1 per document, then average
    document_f1s = []

    # Class-level Macro-F1: track per-class counts for later averaging
    from collections import defaultdict
    class_tp = defaultdict(int)
    class_fp = defaultdict(int)
    class_fn = defaultdict(int)

    # Get unique documents
    docs = pd.unique(
        pd.concat([user_annotations.note_id, target_annotations.note_id])
    )

    # Evaluate each document
    for doc_id in tqdm(docs, desc="Evaluating documents"):
        doc_preds = user_annotations[user_annotations.note_id == doc_id]
        doc_gts = target_annotations[target_annotations.note_id == doc_id]

        # Track matched predictions for class-level metrics
        matched_preds = set()

        # For each GT annotation, find exact span match
        for _, gt_row in doc_gts.iterrows():
            found_match = False

            # Find prediction with exact span match
            for pred_idx, pred_row in doc_preds.iterrows():
                # Check for exact span match
                if pred_row.start == gt_row.start and pred_row.end == gt_row.end:
                    # Check if concept also matches
                    if pred_row.concept_id == gt_row.concept_id:
                        total_tp += 1
                        class_tp[gt_row.concept_id] += 1
                        matched_preds.add(pred_idx)
                        found_match = True
                        break

            if not found_match:
                total_fn += 1
                class_fn[gt_row.concept_id] += 1

        # Count false positives (predictions that didn't correctly match any GT)
        num_fp = len(doc_preds) - len(matched_preds)
        total_fp += num_fp

        # Track class-level FPs
        for pred_idx, pred_row in doc_preds.iterrows():
            if pred_idx not in matched_preds:
                class_fp[pred_row.concept_id] += 1

        # Calculate F1 for this document for document-level macro-F1
        doc_tp = len(matched_preds)
        _, _, doc_f1 = calculate_f1(doc_tp, num_fp, len(doc_gts) - doc_tp)
        document_f1s.append(doc_f1)

    # Calculate micro metrics
    micro_precision, micro_recall, micro_f1 = calculate_f1(total_tp, total_fp, total_fn)

    # Calculate document-level macro-F1
    macro_f1_doc = np.mean(document_f1s) if document_f1s else 0.0

    # Calculate class-level macro-F1
    all_concepts = set(class_tp.keys()) | set(class_fp.keys()) | set(class_fn.keys())
    class_f1s = []
    for concept in all_concepts:
        tp = class_tp[concept]
        fp = class_fp[concept]
        fn = class_fn[concept]
        _, _, f1 = calculate_f1(tp, fp, fn)
        class_f1s.append(f1)

    macro_f1_class = np.mean(class_f1s) if class_f1s else 0.0

    return {
        'micro_precision': micro_precision,
        'micro_recall': micro_recall,
        'micro_f1': micro_f1,
        'macro_f1_doc': macro_f1_doc,
        'macro_f1_class': macro_f1_class,
        'total_tp': total_tp,
        'total_fp': total_fp,
        'total_fn': total_fn,
        'num_documents': len(docs),
        'num_classes': len(all_concepts),
    }


def main(
    user_annotations_path: Path,
    target_annotations_path: Path,
):
    """
    Evaluate A2KB (end-to-end) performance.

    Uses exact span match (IOU = 1.0) for annotation matching.

    Args:
        user_annotations_path: Path to predictions CSV
        target_annotations_path: Path to ground truth CSV
    """
    print("=" * 80)
    print("A2KB (ANNOTATION TO KNOWLEDGE BASE) EVALUATION")
    print("=" * 80)
    print()
    print(f"Predictions: {user_annotations_path}")
    print(f"Ground truth: {target_annotations_path}")
    print(f"Matching criterion: Exact span match (IOU = 1.0)")
    print()

    # Load data
    user_annotations = pd.read_csv(user_annotations_path)
    target_annotations = pd.read_csv(target_annotations_path)

    print(f"Loaded {len(user_annotations)} predictions and {len(target_annotations)} GT annotations")
    print()

    # Calculate A2KB metrics
    results = evaluate_a2kb(user_annotations, target_annotations)

    # Print results
    print()
    print("=" * 80)
    print("RESULTS")
    print("=" * 80)
    print()

    print(f"Documents evaluated:               {results['num_documents']}")
    print(f"Unique concepts:                   {results['num_classes']}")
    print(f"Total GT annotations:              {len(target_annotations)}")
    print(f"Total predictions:                 {len(user_annotations)}")
    print()

    print(f"True Positives:                    {results['total_tp']}")
    print(f"False Positives:                   {results['total_fp']}")
    print(f"False Negatives:                   {results['total_fn']}")
    print()

    print("MICRO METRICS (corpus-level):")
    print(f"  Precision:                       {results['micro_precision']:.4f}")
    print(f"  Recall:                          {results['micro_recall']:.4f}")
    print(f"  F1:                              {results['micro_f1']:.4f}")
    print()

    print("MACRO METRICS:")
    print(f"  Document-level Macro-F1:         {results['macro_f1_doc']:.4f}")
    print(f"    (F1 per document, then averaged)")
    print(f"  Class-level Macro-F1:            {results['macro_f1_class']:.4f}")
    print(f"    (F1 per concept, then averaged)")
    print()

    # Interpretation
    print("=" * 80)
    print("INTERPRETATION")
    print("=" * 80)
    print()
    print("A2KB evaluates end-to-end entity linking performance.")
    print("Both span detection AND concept linking must be correct for a true positive.")
    print()

    micro_f1 = results['micro_f1']
    if micro_f1 >= 0.8:
        print("Result: EXCELLENT end-to-end performance")
    elif micro_f1 >= 0.6:
        print("Result: GOOD end-to-end performance")
    elif micro_f1 >= 0.4:
        print("Result: MODERATE performance - room for improvement")
    else:
        print("Result: POOR performance - significant issues in detection and/or linking")
    print()

    # Provide guidance
    precision = results['micro_precision']
    recall = results['micro_recall']

    if precision < 0.5:
        print("NOTE: Low precision suggests many false positives (hallucinations or wrong links).")
    if recall < 0.5:
        print("NOTE: Low recall suggests many missed mentions or incorrect span boundaries.")
    if precision < 0.5 or recall < 0.5:
        print("      Use evaluation_analysis.py for detailed error breakdown.")


if __name__ == "__main__":
    typer.run(main)


# Example usage:
# python research/scripts/eval_a2kb.py \
#   research/data/merged_dict_gatortron_krissbert_linked.csv \
#   research/data/test_annotations_cleaned.csv
