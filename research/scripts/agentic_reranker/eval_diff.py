#!/usr/bin/env python3
"""
Evaluation diff: compare Recall@K and MRR before vs after reranking.

Usage:
    python eval_diff.py \\
        --before data/merged_linked_enriched.csv \\
        --after research/results/reranked/reranked_predictions.csv \\
        --gold research/data/test_annotations.csv \\
        --output research/results/reranked/diff_report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

# Add parent directory to path
SCRIPTS_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(SCRIPTS_DIR))

from eval_topk import normalize_concept_id, parse_candidates

KS = [1, 5, 10, 20]


# ============================================================================
# METRIC COMPUTATION
# ============================================================================


def build_pred_map(
    pred: pd.DataFrame,
) -> Dict[Tuple[str, int, int], List[str]]:
    """Build prediction map: (note_id, start, end) -> candidate list."""
    pred_map: Dict[Tuple[str, int, int], List[str]] = {}
    for r in pred.itertuples(index=False):
        key = (str(r.note_id), int(r.start), int(r.end))
        row_dict = r._asdict() if hasattr(r, "_asdict") else dict(zip(pred.columns, r))
        cands = parse_candidates(row_dict)
        if not cands:
            continue
        if key not in pred_map or len(cands) > len(pred_map[key]):
            pred_map[key] = cands
    return pred_map


def compute_ranks(
    pred_map: Dict[Tuple[str, int, int], List[str]],
    gold: pd.DataFrame,
) -> List[Optional[int]]:
    """Compute rank of gold concept in predictions for each gold mention."""
    ranks: List[Optional[int]] = []
    for g in gold.itertuples(index=False):
        key = (str(g.note_id), int(g.start), int(g.end))
        gold_cid = g.concept_id
        cands = pred_map.get(key)
        if not cands:
            ranks.append(None)
            continue
        rnk = None
        for i, cid in enumerate(cands, start=1):
            if cid == gold_cid:
                rnk = i
                break
        ranks.append(rnk)
    return ranks


def compute_metrics(ranks: List[Optional[int]], n: int) -> dict:
    """Compute Recall@K and MRR from ranks."""
    result = {}
    for k in KS:
        result[f"recall_at_{k}"] = (
            sum(1 for r in ranks if r is not None and r <= k) / n if n else 0.0
        )
    result["mrr"] = (
        sum((1.0 / r) for r in ranks if r is not None and r > 0) / n if n else 0.0
    )
    return result


def classify_mentions(
    before_map: Dict[Tuple[str, int, int], List[str]],
    after_map: Dict[Tuple[str, int, int], List[str]],
    gold: pd.DataFrame,
) -> dict:
    """Classify each mention as improved, degraded, or unchanged."""
    improved = []
    degraded = []
    unchanged = []

    for g in gold.itertuples(index=False):
        key = (str(g.note_id), int(g.start), int(g.end))
        gold_cid = g.concept_id
        mention = getattr(g, "mention", "")

        before_cands = before_map.get(key)
        after_cands = after_map.get(key)

        if not before_cands and not after_cands:
            continue

        def get_rank(cands: Optional[List[str]]) -> Optional[int]:
            if not cands:
                return None
            for i, cid in enumerate(cands, start=1):
                if cid == gold_cid:
                    return i
            return None

        before_rank = get_rank(before_cands)
        after_rank = get_rank(after_cands)

        entry = {
            "note_id": str(g.note_id),
            "start": int(g.start),
            "end": int(g.end),
            "mention": mention,
            "gold_concept_id": gold_cid,
            "before_rank": before_rank,
            "after_rank": after_rank,
        }

        if before_rank is None and after_rank is None:
            unchanged.append(entry)
        elif after_rank is not None and (
            before_rank is None or after_rank < before_rank
        ):
            improved.append(entry)
        elif before_rank is not None and (
            after_rank is None or after_rank > before_rank
        ):
            degraded.append(entry)
        else:
            unchanged.append(entry)

    return {
        "improved": improved,
        "degraded": degraded,
        "unchanged": unchanged,
    }


# ============================================================================
# MAIN
# ============================================================================


def classify_drops(
    after: pd.DataFrame,
    gold: pd.DataFrame,
) -> dict:
    """Classify dropped predictions as correct or incorrect.

    A drop is correct if the prediction was a false positive (no matching gold).
    A drop is incorrect if the prediction was a true positive or correctable.
    """
    if "action" not in after.columns:
        return {"correct_drops": 0, "incorrect_drops": 0, "details": []}

    drops = after[after["action"] == "drop"]
    if drops.empty:
        return {"correct_drops": 0, "incorrect_drops": 0, "details": []}

    gold_keys = set()
    for _, row in gold.iterrows():
        gold_keys.add((str(row["note_id"]), int(row["start"]), int(row["end"])))

    correct = 0
    incorrect = 0
    details = []

    for _, row in drops.iterrows():
        key = (str(row["note_id"]), int(row["start"]), int(row["end"]))
        is_fp = key not in gold_keys
        if is_fp:
            correct += 1
        else:
            incorrect += 1
        details.append({
            "note_id": str(row["note_id"]),
            "start": int(row["start"]),
            "end": int(row["end"]),
            "mention": row.get("mention", ""),
            "drop_reason": row.get("drop_reason", ""),
            "was_false_positive": is_fp,
        })

    return {"correct_drops": correct, "incorrect_drops": incorrect, "details": details}


def classify_span_modifications(
    after: pd.DataFrame,
    gold: pd.DataFrame,
) -> dict:
    """Classify span modifications as correct or incorrect.

    A modification is correct if the new span matches a gold span.
    """
    if "action" not in after.columns:
        return {"correct_mods": 0, "incorrect_mods": 0, "details": []}

    mods = after[after["action"] == "modify_span"]
    if mods.empty:
        return {"correct_mods": 0, "incorrect_mods": 0, "details": []}

    gold_keys = set()
    for _, row in gold.iterrows():
        gold_keys.add((str(row["note_id"]), int(row["start"]), int(row["end"])))

    correct = 0
    incorrect = 0
    details = []

    for _, row in mods.iterrows():
        new_key = (str(row["note_id"]), int(row["start"]), int(row["end"]))
        matches_gold = new_key in gold_keys
        if matches_gold:
            correct += 1
        else:
            incorrect += 1
        details.append({
            "note_id": str(row["note_id"]),
            "start": int(row["start"]),
            "end": int(row["end"]),
            "mention": row.get("mention", ""),
            "original_start": int(row["original_start"]) if "original_start" in row and pd.notna(row.get("original_start")) else None,
            "original_end": int(row["original_end"]) if "original_end" in row and pd.notna(row.get("original_end")) else None,
            "matches_gold_span": matches_gold,
        })

    return {"correct_mods": correct, "incorrect_mods": incorrect, "details": details}


def run_diff(
    before_path: Path,
    after_path: Path,
    gold_path: Path,
    output_path: Optional[Path] = None,
) -> dict:
    """Run the before/after diff and return the report.

    Args:
        before_path: Path to original (before reranking) predictions CSV.
        after_path: Path to reranked predictions CSV.
        gold_path: Path to gold annotations CSV.
        output_path: Optional path to save JSON report.

    Returns:
        Dict with metrics_before, metrics_after, deltas, and per-mention analysis.
    """
    before = pd.read_csv(before_path)
    after = pd.read_csv(after_path)
    gold = pd.read_csv(gold_path)

    # Normalize
    for df in [before, after]:
        df["note_id"] = df["note_id"].astype(str)
        for c in ["start", "end"]:
            df[c] = df[c].astype(int)

    gold["note_id"] = gold["note_id"].astype(str)
    for c in ["start", "end"]:
        gold[c] = gold[c].astype(int)
    gold["concept_id"] = gold["concept_id"].apply(normalize_concept_id)

    n = len(gold)

    # Build prediction maps
    before_map = build_pred_map(before)
    after_map = build_pred_map(after)

    # Compute ranks
    before_ranks = compute_ranks(before_map, gold)
    after_ranks = compute_ranks(after_map, gold)

    # Compute metrics
    metrics_before = compute_metrics(before_ranks, n)
    metrics_after = compute_metrics(after_ranks, n)

    # Compute deltas
    deltas = {}
    for key in metrics_before:
        deltas[key] = round(metrics_after[key] - metrics_before[key], 6)

    # Classify per-mention changes
    per_mention = classify_mentions(before_map, after_map, gold)

    # Classify drops and span modifications
    drop_analysis = classify_drops(after, gold)
    span_mod_analysis = classify_span_modifications(after, gold)

    # Build report
    report = {
        "gold_mentions": n,
        "metrics_before": {k: round(v, 4) for k, v in metrics_before.items()},
        "metrics_after": {k: round(v, 4) for k, v in metrics_after.items()},
        "deltas": {k: round(v, 4) for k, v in deltas.items()},
        "per_mention_summary": {
            "improved": len(per_mention["improved"]),
            "degraded": len(per_mention["degraded"]),
            "unchanged": len(per_mention["unchanged"]),
        },
        "degraded_mentions": per_mention["degraded"][:50],  # Limit for readability
        "improved_mentions": per_mention["improved"][:50],
        "drop_analysis": {
            "correct_drops": drop_analysis["correct_drops"],
            "incorrect_drops": drop_analysis["incorrect_drops"],
            "details": drop_analysis["details"][:20],
        },
        "span_modification_analysis": {
            "correct_mods": span_mod_analysis["correct_mods"],
            "incorrect_mods": span_mod_analysis["incorrect_mods"],
            "details": span_mod_analysis["details"][:20],
        },
    }

    # Print console table
    print("\n" + "=" * 60)
    print("RERANKING EVALUATION DIFF")
    print("=" * 60)
    print(f"\nGold mentions: {n}")
    print(f"\n{'Metric':<15} {'Before':>10} {'After':>10} {'Delta':>10}")
    print("-" * 45)
    for key in metrics_before:
        b = metrics_before[key]
        a = metrics_after[key]
        d = deltas[key]
        sign = "+" if d > 0 else ""
        print(f"{key:<15} {b:>10.4f} {a:>10.4f} {sign}{d:>9.4f}")

    print(f"\nPer-mention: {len(per_mention['improved'])} improved, "
          f"{len(per_mention['degraded'])} degraded, "
          f"{len(per_mention['unchanged'])} unchanged")

    if per_mention["degraded"]:
        print(f"\nDegraded mentions (first 5):")
        for entry in per_mention["degraded"][:5]:
            print(
                f"  {entry['mention']!r} "
                f"(rank {entry['before_rank']} -> {entry['after_rank']})"
            )

    # Drop analysis
    total_drops = drop_analysis["correct_drops"] + drop_analysis["incorrect_drops"]
    if total_drops > 0:
        print(f"\nDrop analysis: {total_drops} total")
        print(f"  Correct drops (was FP): {drop_analysis['correct_drops']}")
        print(f"  Incorrect drops (was TP/correctable): {drop_analysis['incorrect_drops']}")

    # Span modification analysis
    total_mods = span_mod_analysis["correct_mods"] + span_mod_analysis["incorrect_mods"]
    if total_mods > 0:
        print(f"\nSpan modification analysis: {total_mods} total")
        print(f"  Correct (matches gold span): {span_mod_analysis['correct_mods']}")
        print(f"  Incorrect (doesn't match gold): {span_mod_analysis['incorrect_mods']}")

    # Save report
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2))
        print(f"\nReport saved to: {output_path}")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare Recall@K/MRR before vs after reranking"
    )
    parser.add_argument(
        "--before", required=True, type=Path, help="Original predictions CSV"
    )
    parser.add_argument(
        "--after", required=True, type=Path, help="Reranked predictions CSV"
    )
    parser.add_argument(
        "--gold", required=True, type=Path, help="Gold annotations CSV"
    )
    parser.add_argument(
        "--output", type=Path, default=None, help="Output JSON report path"
    )
    args = parser.parse_args()

    run_diff(args.before, args.after, args.gold, args.output)


if __name__ == "__main__":
    main()
