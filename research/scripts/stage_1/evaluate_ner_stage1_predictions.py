"""
Evaluate NER predictions using nervaluate.
Compares multiple model predictions against ground truth annotations.

Applies minimal preprocessing:
1. Dedup overlapping spans (longest wins)
2. Remove exact duplicates
"""

import os
import sys
import json
import argparse
from pathlib import Path
from collections import defaultdict
from typing import List, Dict, Any, Tuple

import pandas as pd
from nervaluate import Evaluator
import warnings
warnings.filterwarnings("ignore")

# Import preprocessing function from preprocess.py
STAGE1_DIR = Path(__file__).parent
sys.path.insert(0, str(STAGE1_DIR))
from preprocess import dedup_longest_wins


# =========================
# PREPROCESSING
# =========================

def preprocess_spans(
    df: pd.DataFrame,
    notes_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Apply minimal preprocessing to spans.

    1. Remove exact duplicates
    2. Remove overlapping/nested spans (longest wins)
    """
    if df.empty:
        return df

    df = df.copy()
    df["note_id"] = df["note_id"].astype(str)

    # Step 1: Remove exact duplicates first
    df = df.drop_duplicates(subset=["note_id", "start", "end"])

    # Step 2: Dedup overlapping AND nested spans (longest wins)
    df, _ = dedup_longest_wins(df, "note_id", "start", "end")

    return df


# =========================
# DATA LOADING
# =========================

def load_predictions(pred_path: str, notes_df: pd.DataFrame = None, preprocess: bool = True) -> Dict[str, List[Dict]]:
    """Load predictions CSV and group by note_id."""
    df = pd.read_csv(pred_path)
    df["note_id"] = df["note_id"].astype(str)

    # Apply preprocessing if notes provided
    if preprocess and notes_df is not None:
        original_count = len(df)
        df = preprocess_spans(df, notes_df)
        print(f"  Preprocessing: {original_count} -> {len(df)} spans ({len(df)/max(1,original_count):.1%} kept)")

    # Handle different column names for entity type
    type_col = None
    for col in ["type", "graph_type", "label", "entity_type"]:
        if col in df.columns:
            type_col = col
            break

    if type_col is None:
        raise ValueError(f"Could not find type column in predictions. Available columns: {df.columns.tolist()}")

    predictions = defaultdict(list)
    for _, row in df.iterrows():
        predictions[row["note_id"]].append({
            "start": int(row["start"]),
            "end": int(row["end"]),
            "label": normalize_type(row[type_col]),
        })

    return dict(predictions)


def load_ground_truth(annotations_path: str, notes_path: str = None) -> Dict[str, List[Dict]]:
    """Load ground truth annotations and group by note_id."""
    df = pd.read_csv(annotations_path)
    df["note_id"] = df["note_id"].astype(str)

    # Filter to test notes if notes_path provided
    if notes_path:
        notes_df = pd.read_csv(notes_path)
        notes_df["note_id"] = notes_df["note_id"].astype(str)
        test_note_ids = set(notes_df["note_id"].unique())
        df = df[df["note_id"].isin(test_note_ids)]

    # Handle different column names for entity type
    type_col = None
    for col in ["type", "graph_type", "label", "entity_type"]:
        if col in df.columns:
            type_col = col
            break

    if type_col is None:
        raise ValueError(f"Could not find type column. Available columns: {df.columns.tolist()}")

    annotations = defaultdict(list)
    for _, row in df.iterrows():
        if pd.isna(row[type_col]):
            continue
        annotations[row["note_id"]].append({
            "start": int(row["start"]),
            "end": int(row["end"]),
            "label": normalize_type(row[type_col]),
        })

    return dict(annotations)


def normalize_type(type_str: str) -> str:
    """Normalize entity type to consistent format."""
    type_str = str(type_str).lower().strip()

    # Map various formats to standard labels
    type_map = {
        "clinical finding": "finding",
        "finding": "finding",
        "find": "finding",
        "procedure": "procedure",
        "proc": "procedure",
        "body structure": "body",
        "body": "body",
    }

    return type_map.get(type_str, type_str)


# =========================
# EVALUATION
# =========================

def convert_to_nervaluate_format(entities: Dict[str, List[Dict]]) -> List[List[Dict]]:
    """Convert entity dict to nervaluate list format."""
    result = []
    for note_id in sorted(entities.keys()):
        note_entities = []
        for ent in entities[note_id]:
            note_entities.append({
                "start": ent["start"],
                "end": ent["end"],
                "label": ent["label"],
            })
        result.append(note_entities)
    return result


def evaluate_predictions(
    predictions: Dict[str, List[Dict]],
    ground_truth: Dict[str, List[Dict]],
    entity_types: List[str] = None,
) -> Dict[str, Any]:
    """Evaluate predictions against ground truth using nervaluate."""

    # Get common note IDs
    common_ids = set(predictions.keys()) & set(ground_truth.keys())

    if not common_ids:
        print("Warning: No common note IDs between predictions and ground truth!")
        return {}

    # Filter to common IDs and sort
    pred_filtered = {k: predictions.get(k, []) for k in sorted(common_ids)}
    gt_filtered = {k: ground_truth.get(k, []) for k in sorted(common_ids)}

    # Convert to nervaluate format
    pred_list = convert_to_nervaluate_format(pred_filtered)
    gt_list = convert_to_nervaluate_format(gt_filtered)

    # Infer entity types if not provided
    if entity_types is None:
        all_types = set()
        for entities in pred_filtered.values():
            for ent in entities:
                all_types.add(ent["label"])
        for entities in gt_filtered.values():
            for ent in entities:
                all_types.add(ent["label"])
        entity_types = sorted(list(all_types))

    print(f"Evaluating on {len(common_ids)} notes")
    print(f"Entity types: {entity_types}")

    # Run nervaluate (v0.2.0 auto-detects dict format)
    evaluator = Evaluator(gt_list, pred_list, tags=entity_types)

    # Get results - v0.2.0 returns tuple (overall, by_entity, overall_indices, entity_indices)
    results = evaluator.evaluate()

    # Handle both old (tuple) and new (dict) API formats
    if isinstance(results, tuple):
        overall_results, entity_results = results[0], results[1]
    else:
        overall_results = results.get("overall", {})
        entity_results = results.get("entities", {})

    return {
        "overall": overall_results,
        "by_entity": entity_results,
        "num_notes": len(common_ids),
        "entity_types": entity_types,
    }


def get_metric(m, attr, default=0):
    """Get metric from object attribute or dict key."""
    if hasattr(m, attr):
        return getattr(m, attr, default)
    elif isinstance(m, dict):
        return m.get(attr, default)
    return default


def print_results(results: Dict[str, Any], model_name: str):
    """Print evaluation results in a readable format."""
    print(f"\n{'='*60}")
    print(f"Results for: {model_name}")
    print(f"{'='*60}")
    print(f"Notes evaluated: {results.get('num_notes', 'N/A')}")
    print(f"Entity types: {results.get('entity_types', 'N/A')}")

    overall = results.get("overall", {})

    print(f"\n--- Overall Metrics ---")
    for metric_type in ["strict", "exact", "partial", "ent_type"]:
        if metric_type in overall:
            m = overall[metric_type]
            print(f"\n{metric_type.upper()}:")
            print(f"  Precision: {get_metric(m, 'precision'):.4f}")
            print(f"  Recall:    {get_metric(m, 'recall'):.4f}")
            print(f"  F1:        {get_metric(m, 'f1'):.4f}")

    by_entity = results.get("by_entity", {})
    if by_entity:
        print(f"\n--- Per-Entity Metrics (Strict) ---")
        for entity_type, metrics in by_entity.items():
            if "strict" in metrics:
                m = metrics["strict"]
                print(f"\n{entity_type}:")
                print(f"  Precision: {get_metric(m, 'precision'):.4f}")
                print(f"  Recall:    {get_metric(m, 'recall'):.4f}")
                print(f"  F1:        {get_metric(m, 'f1'):.4f}")


def to_json_serializable(obj):
    """Convert evaluation results to JSON-serializable format."""
    if isinstance(obj, dict):
        return {k: to_json_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [to_json_serializable(v) for v in obj]
    elif hasattr(obj, "to_dict"):
        return to_json_serializable(obj.to_dict())
    elif hasattr(obj, "__dict__"):
        return to_json_serializable(vars(obj))
    else:
        return obj


# =========================
# MAIN
# =========================

def main():
    parser = argparse.ArgumentParser(description="Evaluate NER predictions using nervaluate")
    parser.add_argument("--predictions", type=str, nargs="+", required=True,
                        help="Path(s) to prediction CSV file(s)")
    parser.add_argument("--ground_truth", type=str, required=True,
                        help="Path to ground truth annotations CSV")
    parser.add_argument("--notes", type=str, default=None,
                        help="Path to test notes CSV (required for preprocessing)")
    parser.add_argument("--output", type=str, default=None,
                        help="Path to save results JSON")
    parser.add_argument("--entity_types", type=str, nargs="+", default=None,
                        help="Entity types to evaluate (default: auto-detect)")
    parser.add_argument("--no-preprocess", dest="preprocess", action="store_false",
                        help="Disable preprocessing of predictions (default: preprocess enabled)")
    parser.set_defaults(preprocess=True)
    args = parser.parse_args()

    # Load notes if provided (needed for preprocessing and filtering)
    notes_df = None
    if args.notes:
        print(f"Loading notes from: {args.notes}")
        notes_df = pd.read_csv(args.notes)
        notes_df["note_id"] = notes_df["note_id"].astype(str)
        print(f"Loaded {len(notes_df)} notes")
    elif args.preprocess:
        print("Warning: --notes not provided, preprocessing will be skipped")
        args.preprocess = False

    # Load ground truth
    print(f"\nLoading ground truth from: {args.ground_truth}")
    ground_truth = load_ground_truth(args.ground_truth, args.notes)
    print(f"Loaded {len(ground_truth)} notes with annotations")

    all_results = {}

    # Evaluate each prediction file
    for pred_path in args.predictions:
        model_name = Path(pred_path).stem
        print(f"\n{'#'*60}")
        print(f"Evaluating: {model_name}")
        print(f"{'#'*60}")

        # Load predictions (with optional preprocessing)
        predictions = load_predictions(pred_path, notes_df=notes_df, preprocess=args.preprocess)
        print(f"Loaded {len(predictions)} notes with predictions")

        # Evaluate
        results = evaluate_predictions(
            predictions=predictions,
            ground_truth=ground_truth,
            entity_types=args.entity_types,
        )

        # Print results
        print_results(results, model_name)

        all_results[model_name] = results

    # Save results if output specified
    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(to_json_serializable(all_results), f, indent=2)
        print(f"\nResults saved to: {args.output}")

    # Print summary comparison
    if len(args.predictions) > 1:
        print(f"\n{'='*60}")
        print("SUMMARY COMPARISON (Strict F1)")
        print(f"{'='*60}")
        print(f"{'Model':<40} {'F1':>10}")
        print("-" * 52)
        for model_name, results in all_results.items():
            strict = results.get("overall", {}).get("strict")
            f1 = get_metric(strict, "f1") if strict else 0
            print(f"{model_name:<40} {f1:>10.4f}")


if __name__ == "__main__":
    main()


# Example usage (run from project root):
# python research/scripts/stage_1/evaluate_ner_stage1_predictions.py \
#     --predictions \
#         research/results/gatortron_lora_output/gatortron_large_lora_test_predictions.csv \
#         research/results/gliner_model_output/final_model_mentions_test.csv \
#         research/results/bioclinical_bert_output/bioclinicalbert_test_predictions.csv \
#         "scratch/winners/2nd Place/output/biomedbert_test_predictions.csv" \
#     --ground_truth research/data/test_annotations_cleaned.csv \
#     --notes research/data/mimic-iv_notes_test_set.csv \
#     --output research/results/stage1_output/nervaluate_all_models_evaluation_results.json