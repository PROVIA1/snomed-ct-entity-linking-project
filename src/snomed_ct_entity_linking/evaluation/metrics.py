"""
Evaluation metrics for NER and entity linking.
"""

from typing import List

import numpy as np
import pandas as pd
import scipy.sparse as sp


class CharSpanEvaluator:
    """
    Evaluates NER using character-level and span-level metrics.

    Metrics include:
    - Character-level: Precision, Recall, F1, IoU
    - Span-level: Exact and Partial matching
    """

    def char_level_metrics(
        self,
        text: str,
        pred_spans: list[tuple[int, int]],
        true_spans: list[tuple[int, int]],
    ) -> dict[str, float]:
        """
        Calculate character-level metrics.

        For each character in text:
        - pred_mask[i] = 1 if character i is in any predicted span
        - true_mask[i] = 1 if character i is in any ground truth span

        Then calculate: precision, recall, F1, IoU

        Args:
            text: Original text
            pred_spans: Predicted (start, end) character spans
            true_spans: Ground truth (start, end) character spans

        Returns:
            Dictionary with precision, recall, f1, iou
        """
        if len(text) == 0:
            return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "iou": 0.0}

        # Create character-level masks
        pred_mask = np.zeros(len(text), dtype=bool)
        true_mask = np.zeros(len(text), dtype=bool)

        # Fill predicted mask
        for start, end in pred_spans:
            if start < len(text) and end <= len(text):
                pred_mask[start:end] = True

        # Fill ground truth mask
        for start, end in true_spans:
            if start < len(text) and end <= len(text):
                true_mask[start:end] = True

        # Calculate metrics
        tp = np.sum(pred_mask & true_mask)  # True positives
        fp = np.sum(pred_mask & ~true_mask)  # False positives
        fn = np.sum(~pred_mask & true_mask)  # False negatives

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0

        return {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "iou": float(iou),
        }

    def span_level_metrics(
        self,
        pred_spans: list[tuple[int, int]],
        true_spans: list[tuple[int, int]],
    ) -> dict[str, float]:
        """
        Calculate span-level metrics.

        Exact match: (start, end) must match exactly
        Partial match: Any character overlap counts

        Args:
            pred_spans: Predicted (start, end) character spans
            true_spans: Ground truth (start, end) character spans

        Returns:
            Dictionary with exact and partial precision/recall/f1
        """
        pred_set = set(pred_spans)
        true_set = set(true_spans)

        # EXACT MATCH
        exact_matches = pred_set & true_set
        exact_precision = len(exact_matches) / len(pred_set) if pred_set else 0.0
        exact_recall = len(exact_matches) / len(true_set) if true_set else 0.0
        exact_f1 = (
            2 * exact_precision * exact_recall / (exact_precision + exact_recall)
            if (exact_precision + exact_recall) > 0
            else 0.0
        )

        # PARTIAL MATCH (any overlap)
        partial_matches_pred = 0
        partial_matches_true = 0

        # Count how many predicted spans overlap with at least one true span
        for pred_start, pred_end in pred_spans:
            for true_start, true_end in true_spans:
                # Check if there's any overlap
                if not (pred_end <= true_start or pred_start >= true_end):
                    partial_matches_pred += 1
                    break

        # Count how many true spans overlap with at least one predicted span
        for true_start, true_end in true_spans:
            for pred_start, pred_end in pred_spans:
                if not (pred_end <= true_start or pred_start >= true_end):
                    partial_matches_true += 1
                    break

        partial_precision = partial_matches_pred / len(pred_spans) if pred_spans else 0.0
        partial_recall = partial_matches_true / len(true_spans) if true_spans else 0.0
        partial_f1 = (
            2 * partial_precision * partial_recall / (partial_precision + partial_recall)
            if (partial_precision + partial_recall) > 0
            else 0.0
        )

        return {
            "exact_precision": float(exact_precision),
            "exact_recall": float(exact_recall),
            "exact_f1": float(exact_f1),
            "partial_precision": float(partial_precision),
            "partial_recall": float(partial_recall),
            "partial_f1": float(partial_f1),
        }


def iou_per_class(
    user_annotations: pd.DataFrame, target_annotations: pd.DataFrame
) -> List[float]:
    """
    Calculate the IoU metric for each class in a set of annotations.

    Both DataFrames must have columns: note_id, start, end, concept_id

    Args:
        user_annotations: Predicted annotations DataFrame
        target_annotations: Ground truth annotations DataFrame

    Returns:
        List of IoU values, one per concept class
    """
    # Get mapping from note_id to index in array
    docs = np.unique(
        np.concatenate([user_annotations.note_id, target_annotations.note_id])
    )
    doc_index_mapping = dict(zip(docs, range(len(docs))))

    # Identify union of categories in GT and PRED
    cats = np.unique(
        np.concatenate([user_annotations.concept_id, target_annotations.concept_id])
    )

    # Find max character index in GT or PRED
    max_end = np.max(np.concatenate([user_annotations.end, target_annotations.end]))

    # Populate matrices for keeping track of character class categorization
    def populate_char_mtx(n_rows, n_cols, annot_df):
        mtx = sp.lil_array((n_rows, n_cols), dtype=np.uint64)
        for row in annot_df.itertuples():
            doc_index = doc_index_mapping[row.note_id]
            mtx[doc_index, row.start : row.end] = row.concept_id
        return mtx.tocsr()

    gt_mtx = populate_char_mtx(docs.shape[0], max_end, target_annotations)
    pred_mtx = populate_char_mtx(docs.shape[0], max_end, user_annotations)

    # Calculate IoU per category
    ious = []
    for cat in cats:
        gt_cat = gt_mtx == cat
        pred_cat = pred_mtx == cat
        # sparse matrices don't support bitwise operators, but the _cat matrices
        # have bool dtypes so when we multiply/add them we end up with only T/F values
        intersection = gt_cat * pred_cat
        union = gt_cat + pred_cat
        iou = intersection.sum() / union.sum()
        ious.append(float(iou))

    return ious


def macro_iou(
    user_annotations: pd.DataFrame, target_annotations: pd.DataFrame
) -> float:
    """
    Compute macro-averaged character IoU.

    Args:
        user_annotations: Predicted annotations DataFrame
        target_annotations: Ground truth annotations DataFrame

    Returns:
        Macro-averaged IoU score
    """
    ious = iou_per_class(user_annotations, target_annotations)
    return float(np.mean(ious)) if ious else 0.0
