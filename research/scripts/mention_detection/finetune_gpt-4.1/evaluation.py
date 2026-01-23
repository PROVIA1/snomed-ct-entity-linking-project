"""Evaluation metrics for entity recognition."""

import numpy as np
import pandas as pd


def compute_metrics(note_id, annotated_words, inference_words):
    """Compute precision, recall, F1 for a single note."""
    annotated_words_set = set([x.lower().replace("\n", "").strip() for x in annotated_words])
    inference_words_set = set([x.lower().replace("\n", "").strip() for x in inference_words])

    true_positives = inference_words_set.intersection(annotated_words_set)
    false_positives = inference_words_set.difference(annotated_words_set)
    false_negatives = annotated_words_set.difference(inference_words_set)

    precision = np.round(
        len(true_positives) / (len(true_positives) + len(false_positives))
        if (len(true_positives) + len(false_positives)) > 0
        else 0,
        3,
    )

    recall = np.round(
        len(true_positives) / (len(true_positives) + len(false_negatives))
        if (len(true_positives) + len(false_negatives)) > 0
        else 0,
        3,
    )

    f1_score = np.round(
        2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0, 3
    )

    metrics = [
        note_id,
        str(len(true_positives)),
        str(len(false_positives)),
        str(len(false_negatives)),
        str(precision),
        str(recall),
        str(f1_score),
    ]
    return metrics


def compute_metrics_df(df_ground_truth, df_predictions):
    """Compute metrics across all notes."""
    results = []

    note_ids = set(df_ground_truth["note_id"].unique()) | set(df_predictions["note_id"].unique())

    for note_id in note_ids:
        gt_texts = df_ground_truth[df_ground_truth["note_id"] == note_id]["text"].tolist()
        pred_texts = df_predictions[df_predictions["note_id"] == note_id]["text"].tolist()

        metrics = compute_metrics(note_id, gt_texts, pred_texts)
        results.append(metrics)

    df_results = pd.DataFrame(
        results,
        columns=["note_id", "TP", "FP", "FN", "Precision", "Recall", "F1"]
    )

    total_tp = df_results["TP"].astype(int).sum()
    total_fp = df_results["FP"].astype(int).sum()
    total_fn = df_results["FN"].astype(int).sum()

    agg_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    agg_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    agg_f1 = 2 * (agg_precision * agg_recall) / (agg_precision + agg_recall) if (agg_precision + agg_recall) > 0 else 0

    print(f"\n--- Aggregate Metrics ---")
    print(f"Total TP: {total_tp}")
    print(f"Total FP: {total_fp}")
    print(f"Total FN: {total_fn}")
    print(f"Precision: {agg_precision:.3f}")
    print(f"Recall: {agg_recall:.3f}")
    print(f"F1: {agg_f1:.3f}")

    return df_results


def get_false_positives(df_ground_truth, df_predictions):
    """Get predictions not in ground truth."""
    gt_set = set(
        df_ground_truth.apply(
            lambda x: f"{x['note_id']}_{x['start']}_{x['end']}", axis=1
        )
    )

    fps = df_predictions[
        ~df_predictions.apply(
            lambda x: f"{x['note_id']}_{x['start']}_{x['end']}", axis=1
        ).isin(gt_set)
    ]
    return fps


def get_false_negatives(df_ground_truth, df_predictions):
    """Get ground truth entities not predicted."""
    pred_set = set(
        df_predictions.apply(
            lambda x: f"{x['note_id']}_{x['start']}_{x['end']}", axis=1
        )
    )

    fns = df_ground_truth[
        ~df_ground_truth.apply(
            lambda x: f"{x['note_id']}_{x['start']}_{x['end']}", axis=1
        ).isin(pred_set)
    ]
    return fns
