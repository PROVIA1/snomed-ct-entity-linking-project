#!/usr/bin/env python3
"""
Run a reranking experiment on N mentions and evaluate the impact.

This script:
1. Loads the enriched Stage 2 predictions
2. Reranks the first N mentions using the LLM agent
3. Builds a merged predictions CSV (reranked + original unchanged)
4. Evaluates before vs after using eval_topk metrics
5. Prints a detailed diff report

Usage:
    python run_experiment.py --n 500 --backend anthropic --concurrency 10
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from pathlib import Path

import pandas as pd

# Add parent directory to path
SCRIPTS_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(SCRIPTS_DIR))

# Load .env.local for API keys
_PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
_env_local = _PROJECT_ROOT / ".env.local"
if _env_local.exists():
    for _line in _env_local.read_text().splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _key, _, _value = _line.partition("=")
            os.environ.setdefault(_key.strip(), _value.strip())

from agentic_reranker.config import RerankerConfig
from agentic_reranker.agent import RerankingAgent, RerankingInput
from agentic_reranker.run_reranking import (
    load_enriched_mentions,
    mentions_to_reranked_dataframe,
    _parse_synonyms,
    _parse_parents,
    _parse_relationships,
)
from agentic_reranker.eval_diff import run_diff
from eval_topk import normalize_concept_id, parse_candidates

PROJECT_ROOT = SCRIPTS_DIR.parent.parent
DEFAULT_INPUT = (
    PROJECT_ROOT / "data" / "2026-02-16-run-output"
    / "merged_dict_gatortron_krissbert_linked_enriched.csv"
)
DEFAULT_GOLD = (
    PROJECT_ROOT / "data" / "test-set-gold-annotations"
    / "test_annotations_cleaned.csv"
)
RESULTS_DIR = PROJECT_ROOT / "research" / "results" / "reranked"


def build_original_pred_csv(input_path: Path, output_path: Path) -> None:
    """Build an eval_topk-compatible CSV from the enriched predictions.

    The enriched CSV doesn't have a concept_id column, so we derive it
    from concept_candidates (first candidate = top-1 prediction).
    """
    if output_path.exists():
        return  # Already built

    print("  Building original predictions in eval_topk format...")
    df = pd.read_csv(input_path, dtype=str)

    # concept_id = first of concept_candidates
    def extract_top1(row):
        cands = str(row.get("concept_candidates", "")).split("|")
        return normalize_concept_id(cands[0]) if cands else ""

    df["concept_id"] = df.apply(extract_top1, axis=1)

    # Keep eval-compatible columns
    out = df[["note_id", "start", "end", "mention", "concept_id", "concept_candidates"]].copy()
    if "candidate_scores" in df.columns:
        # Extract top-1 score
        out["score"] = df["candidate_scores"].apply(
            lambda x: str(x).split("|")[0] if pd.notna(x) else ""
        )
    out.to_csv(output_path, index=False)
    print(f"  Saved: {output_path} ({len(out)} rows)")


def merge_reranked_with_original(
    reranked_df: pd.DataFrame,
    original_path: Path,
    output_path: Path,
) -> None:
    """Merge reranked predictions with the original full predictions.

    Replaces rows in the original CSV that match (note_id, start, end)
    with their reranked versions.
    """
    original = pd.read_csv(original_path, dtype=str)
    original["start"] = original["start"].astype(int)
    original["end"] = original["end"].astype(int)

    reranked_df["start"] = reranked_df["start"].astype(int)
    reranked_df["end"] = reranked_df["end"].astype(int)
    reranked_df["note_id"] = reranked_df["note_id"].astype(str)

    # Build lookup of reranked rows
    reranked_keys = set()
    reranked_map = {}
    for _, row in reranked_df.iterrows():
        key = (str(row["note_id"]), int(row["start"]), int(row["end"]))
        reranked_keys.add(key)
        reranked_map[key] = row

    # Replace matching rows
    merged_rows = []
    replaced = 0
    dropped = 0
    for _, row in original.iterrows():
        key = (str(row["note_id"]), int(row["start"]), int(row["end"]))
        if key in reranked_map:
            rr = reranked_map[key]
            action = rr.get("action", "rerank") if hasattr(rr, "get") else "rerank"
            if action == "drop":
                # Skip dropped predictions
                dropped += 1
                continue
            merged_rows.append({
                "note_id": rr["note_id"],
                "start": rr["start"],
                "end": rr["end"],
                "mention": rr.get("mention", row.get("mention", "")),
                "concept_id": rr["concept_id"],
                "concept_candidates": rr["concept_candidates"],
                "score": rr.get("score", row.get("score", "")),
            })
            replaced += 1
        else:
            merged_rows.append({
                "note_id": row["note_id"],
                "start": row["start"],
                "end": row["end"],
                "mention": row.get("mention", ""),
                "concept_id": row.get("concept_id", ""),
                "concept_candidates": row.get("concept_candidates", ""),
                "score": row.get("score", ""),
            })

    merged = pd.DataFrame(merged_rows)
    merged.to_csv(output_path, index=False)
    print(f"  Merged: {replaced} reranked + {dropped} dropped + {len(merged) - replaced} unchanged = {len(merged)} total")


def compute_precision_recall_f1(
    pred_path: Path, gold_path: Path, label: str = ""
) -> dict:
    """Compute Precision, Recall, and F1 at position 1."""
    pred = pd.read_csv(pred_path, dtype=str)
    gold = pd.read_csv(gold_path, dtype=str)

    pred["note_id"] = pred["note_id"].astype(str)
    pred["start"] = pred["start"].astype(int)
    pred["end"] = pred["end"].astype(int)

    gold["note_id"] = gold["note_id"].astype(str)
    gold["start"] = gold["start"].astype(int)
    gold["end"] = gold["end"].astype(int)
    gold["concept_id"] = gold["concept_id"].apply(normalize_concept_id)

    # Build pred map: (note_id, start, end) -> top-1 concept
    pred_map = {}
    for _, row in pred.iterrows():
        key = (str(row["note_id"]), int(row["start"]), int(row["end"]))
        cid = normalize_concept_id(row.get("concept_id", ""))
        if not cid:
            cands = parse_candidates(row.to_dict())
            cid = cands[0] if cands else ""
        if cid:
            pred_map[key] = cid

    # Gold map
    gold_map = {}
    for _, row in gold.iterrows():
        key = (str(row["note_id"]), int(row["start"]), int(row["end"]))
        gold_map[key] = row["concept_id"]

    # Compute metrics
    tp = 0
    fp = 0
    fn = 0

    for key, gold_cid in gold_map.items():
        pred_cid = pred_map.get(key)
        if pred_cid is None:
            fn += 1
        elif pred_cid == gold_cid:
            tp += 1
        else:
            fp += 1
            fn += 1  # Gold not found

    # Predictions not in gold (false positives from spans not in gold)
    for key in pred_map:
        if key not in gold_map:
            fp += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    print(f"\n{label} Precision/Recall/F1 @1:")
    print(f"  TP: {tp}, FP: {fp}, FN: {fn}")
    print(f"  Precision@1: {precision:.4f}")
    print(f"  Recall@1:    {recall:.4f}")
    print(f"  F1@1:        {f1:.4f}")

    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


async def run_experiment(
    n: int = 500,
    backend: str = "anthropic",
    model: str | None = None,
    concurrency: int = 10,
    offset: int = 0,
    top_k: int = 5,
    max_tokens: int = 4096,
    thinking_budget: int = 0,
    policies_path: Path | None = None,
    allow_drop_action: bool = False,
    max_original_score_for_top1_change: float | None = 0.986,
) -> None:
    """Run the full reranking experiment with evaluation."""
    print("=" * 70)
    print(f"RERANKING EXPERIMENT: {n} mentions")
    print(f"Backend: {backend}, Model: {model or 'env/default'}")
    print(f"Concurrency: {concurrency}, Top-K: {top_k}")
    print(f"Offset: {offset}")
    print(
        "Guardrails: "
        f"allow_drop_action={allow_drop_action}, "
        f"max_original_score_for_top1_change={max_original_score_for_top1_change}"
    )
    print("=" * 70)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    exp_tag = f"exp_{n}_offset{offset}"

    # Step 1: Build original predictions in eval format
    original_pred_path = RESULTS_DIR / "original_predictions_eval.csv"
    build_original_pred_csv(DEFAULT_INPUT, original_pred_path)

    # Step 2: Load mentions
    print(f"\nLoading {n} mentions from offset {offset}...")
    mentions, notes, total_rows = load_enriched_mentions(
        DEFAULT_INPUT, start_row=offset, batch_size=n,
    )
    print(f"  Loaded {len(mentions)} mentions from {len(notes)} notes")
    print(f"  Total rows in CSV: {total_rows}")

    # Step 3: Configure and run reranker
    config = RerankerConfig(
        model=model,
        backend=backend,
        top_k=top_k,
        concurrency=concurrency,
        max_tokens=max_tokens,
        thinking_budget=thinking_budget,
        policies_path=policies_path,
        enable_cache=True,
    )
    agent = RerankingAgent(config=config)
    print(f"  Resolved model: {agent.model}")

    # Prepare inputs
    inputs = []
    for m in mentions:
        note_text = notes.get(m["note_id"], "")
        inputs.append(RerankingInput(
            mention=m["mention"],
            candidates=m["candidates"],
            note_id=m["note_id"],
            note_text=note_text,
            start=m["start"],
            end=m["end"],
            entity_type=m.get("entity_type"),
            top_k=top_k,
        ))

    # Run reranking
    print(f"\nReranking {len(inputs)} mentions (concurrency={concurrency})...")
    start_time = time.time()

    results = await agent.rerank_batch(
        inputs,
        concurrency=concurrency,
        progress_callback=lambda c, t: print(f"  Progress: {c}/{t}", end="\r"),
    )

    elapsed = time.time() - start_time
    per_mention = elapsed / len(results) if results else 0

    # Merge results into mentions
    changed_count = 0
    dropped_count = 0
    modified_count = 0
    for i, (m, result) in enumerate(zip(mentions, results)):
        mentions[i]["reranking"] = {
            "ranked_concept_ids": result.ranked_concept_ids,
            "confidence": result.confidence,
            "reasoning": result.reasoning,
            "turns_used": result.turns_used,
            "tools_called": result.tools_called,
            "original_top1": result.original_top1,
            "reranked_top1": result.reranked_top1,
            "changed": result.changed,
            "action": result.action,
            "dropped": result.dropped,
            "drop_reason": result.drop_reason,
            "modified_span": result.modified_span,
        }
        if result.changed:
            changed_count += 1
        if result.dropped:
            dropped_count += 1
        if result.action == "modify_span":
            modified_count += 1

    print(f"\n\nReranking complete:")
    print(f"  Time: {elapsed:.1f}s total, {per_mention:.1f}s/mention")
    print(f"  Changed top-1: {changed_count}/{len(results)} ({100*changed_count/len(results):.1f}%)")

    # Step 4: Save reranked output
    reranked_df = mentions_to_reranked_dataframe(
        mentions,
        allow_drop_action=allow_drop_action,
        max_original_score_for_top1_change=max_original_score_for_top1_change,
    )
    reranked_only_path = RESULTS_DIR / f"{exp_tag}_reranked_only.csv"
    reranked_df.to_csv(reranked_only_path, index=False)
    print(f"  Reranked output: {reranked_only_path}")
    if "guardrail_applied" in reranked_df.columns:
        guardrail_count = int(reranked_df["guardrail_applied"].sum())
        print(f"  Guardrails applied: {guardrail_count}")

    # Confidence distribution
    if "rerank_confidence" in reranked_df.columns:
        print(f"\n  Confidence distribution:")
        for conf, count in reranked_df["rerank_confidence"].value_counts().items():
            print(f"    {conf}: {count}")

    # Step 5: Build merged predictions (reranked + original unchanged)
    merged_path = RESULTS_DIR / f"{exp_tag}_merged_predictions.csv"
    merge_reranked_with_original(reranked_df, original_pred_path, merged_path)

    # Step 6: Evaluate
    print("\n" + "=" * 70)
    print("EVALUATION")
    print("=" * 70)

    gold_path = DEFAULT_GOLD

    # Run eval_diff (Recall@K and MRR before vs after)
    diff_report_path = RESULTS_DIR / f"{exp_tag}_diff_report.json"
    report = run_diff(
        before_path=original_pred_path,
        after_path=merged_path,
        gold_path=gold_path,
        output_path=diff_report_path,
    )

    # Compute P/R/F1 before and after
    before_prf = compute_precision_recall_f1(original_pred_path, gold_path, label="BEFORE")
    after_prf = compute_precision_recall_f1(merged_path, gold_path, label="AFTER")

    # Delta summary
    print("\n" + "=" * 70)
    print("IMPACT SUMMARY")
    print("=" * 70)
    print(f"  Mentions reranked: {len(results)}")
    print(f"  Top-1 changed (raw): {changed_count}")
    if "rerank_changed_top1" in reranked_df.columns:
        effective_changed = int(reranked_df["rerank_changed_top1"].sum())
        print(f"  Top-1 changed (after guardrails): {effective_changed}")
    print(f"  Time: {elapsed:.1f}s ({per_mention:.1f}s/mention)")

    for metric in ["precision", "recall", "f1"]:
        delta = after_prf[metric] - before_prf[metric]
        sign = "+" if delta > 0 else ""
        print(f"  {metric.capitalize()}@1: {before_prf[metric]:.4f} -> {after_prf[metric]:.4f} ({sign}{delta:.4f})")

    print(f"\n  Diff report: {diff_report_path}")
    print(f"  Merged predictions: {merged_path}")


def main():
    parser = argparse.ArgumentParser(description="Reranking experiment with evaluation")
    parser.add_argument("--n", type=int, default=500, help="Number of mentions to rerank")
    parser.add_argument("--backend", default="anthropic",
        choices=["claude_code_sdk", "anthropic", "ollama", "nvidia", "openai"])
    parser.add_argument("--model", default=None, help="Model name")
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--offset", type=int, default=0, help="Row offset in CSV")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--thinking-budget", type=int, default=0)
    parser.add_argument("--policies", type=Path, default=None,
        help="Path to policies JSON from instruction tuning")
    parser.add_argument(
        "--allow-drop-action",
        action="store_true",
        help="Allow action='drop' in final output (default: blocked for recall safety)",
    )
    parser.add_argument(
        "--max-original-score-for-top1-change",
        type=float,
        default=0.986,
        help="Only keep top-1 changes when original top score is <= this threshold. Use a negative value to disable.",
    )
    args = parser.parse_args()

    asyncio.run(run_experiment(
        n=args.n,
        backend=args.backend,
        model=args.model,
        concurrency=args.concurrency,
        offset=args.offset,
        top_k=args.top_k,
        max_tokens=args.max_tokens,
        thinking_budget=args.thinking_budget,
        policies_path=args.policies,
        allow_drop_action=args.allow_drop_action,
        max_original_score_for_top1_change=(
            None if args.max_original_score_for_top1_change < 0
            else args.max_original_score_for_top1_change
        ),
    ))


if __name__ == "__main__":
    main()
