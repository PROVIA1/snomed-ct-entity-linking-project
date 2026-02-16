#!/usr/bin/env python3
"""
Reranking experiment using Claude Agent SDK with Opus + thinking.

This script must be run OUTSIDE of Claude Code (it uses the SDK which
launches Claude Code as a subprocess - nesting is not allowed).

Usage:
    uv run python research/scripts/agentic_reranker/run_sdk_experiment.py \
        --n 50 --model opus --thinking-budget 10000

    # Full 500-mention experiment:
    uv run python research/scripts/agentic_reranker/run_sdk_experiment.py \
        --n 500 --model opus --thinking-budget 10000 --concurrency 5
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# Add parent directory to path
SCRIPTS_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(SCRIPTS_DIR))

# Load .env.local for API keys (in case anthropic backend is used as fallback)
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
)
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


def compute_report_utils_metrics(pred_df: pd.DataFrame, gold_df: pd.DataFrame) -> dict:
    """Compute metrics using report_utils.py functions."""
    from evaluation.report_utils import (
        compute_iou_metrics,
        compute_span_metrics,
        compute_linking_metrics,
        compute_combined_metrics,
    )

    # Ensure correct types
    for df in [pred_df, gold_df]:
        df["note_id"] = df["note_id"].astype(str)
        df["start"] = df["start"].astype(int)
        df["end"] = df["end"].astype(int)
        df["concept_id"] = pd.to_numeric(df["concept_id"], errors="coerce").fillna(0).astype(np.int64)

    iou = compute_iou_metrics(pred_df, gold_df)
    span = compute_span_metrics(pred_df, gold_df)
    link = compute_linking_metrics(pred_df, gold_df)
    comb = compute_combined_metrics(pred_df, gold_df)

    return {**iou, **span, **link, **comb}


def build_original_pred_csv(input_path: Path, output_path: Path) -> None:
    """Build eval_topk-compatible CSV from enriched predictions."""
    if output_path.exists():
        return

    print("  Building original predictions in eval_topk format...")
    df = pd.read_csv(input_path, dtype=str)

    def extract_top1(row):
        cands = str(row.get("concept_candidates", "")).split("|")
        return normalize_concept_id(cands[0]) if cands else ""

    df["concept_id"] = df.apply(extract_top1, axis=1)
    out = df[["note_id", "start", "end", "mention", "concept_id", "concept_candidates"]].copy()
    if "candidate_scores" in df.columns:
        out["score"] = df["candidate_scores"].apply(
            lambda x: str(x).split("|")[0] if pd.notna(x) else ""
        )
    out.to_csv(output_path, index=False)
    print(f"  Saved: {output_path} ({len(out)} rows)")


def merge_reranked_with_original(
    reranked_df: pd.DataFrame, original_path: Path, output_path: Path
) -> None:
    """Merge reranked rows into full prediction CSV."""
    original = pd.read_csv(original_path, dtype=str)
    original["start"] = original["start"].astype(int)
    original["end"] = original["end"].astype(int)

    reranked_df["start"] = reranked_df["start"].astype(int)
    reranked_df["end"] = reranked_df["end"].astype(int)
    reranked_df["note_id"] = reranked_df["note_id"].astype(str)

    reranked_map = {}
    for _, row in reranked_df.iterrows():
        key = (str(row["note_id"]), int(row["start"]), int(row["end"]))
        reranked_map[key] = row

    merged_rows = []
    replaced = 0
    dropped = 0
    for _, row in original.iterrows():
        key = (str(row["note_id"]), int(row["start"]), int(row["end"]))
        if key in reranked_map:
            rr = reranked_map[key]
            action = rr.get("action", "rerank") if hasattr(rr, "get") else "rerank"
            if action == "drop":
                dropped += 1
                continue
            merged_rows.append({
                "note_id": rr["note_id"], "start": rr["start"], "end": rr["end"],
                "mention": rr.get("mention", row.get("mention", "")),
                "concept_id": rr["concept_id"],
                "concept_candidates": rr["concept_candidates"],
                "score": rr.get("score", row.get("score", "")),
            })
            replaced += 1
        else:
            merged_rows.append({
                "note_id": row["note_id"], "start": row["start"], "end": row["end"],
                "mention": row.get("mention", ""),
                "concept_id": row.get("concept_id", ""),
                "concept_candidates": row.get("concept_candidates", ""),
                "score": row.get("score", ""),
            })

    merged = pd.DataFrame(merged_rows)
    merged.to_csv(output_path, index=False)
    print(f"  Merged: {replaced} reranked + {dropped} dropped + {len(merged) - replaced} unchanged = {len(merged)} total")


async def run_experiment(
    n: int = 50,
    backend: str = "claude_code_sdk",
    model: str = "opus",
    concurrency: int = 3,
    offset: int = 0,
    top_k: int = 5,
    max_tokens: int = 16000,
    thinking_budget: int = 10000,
    allow_drop_action: bool = False,
    max_original_score_for_top1_change: float | None = 0.986,
) -> dict:
    """Run reranking experiment with SDK backend and evaluate."""
    print("=" * 70)
    print(f"RERANKING EXPERIMENT (SDK + Opus + Thinking)")
    print(f"  Mentions: {n}, Offset: {offset}")
    print(f"  Backend: {backend}, Model: {model}")
    print(f"  Concurrency: {concurrency}, Top-K: {top_k}")
    print(f"  Max tokens: {max_tokens}, Thinking budget: {thinking_budget}")
    print(
        "  Guardrails: "
        f"allow_drop_action={allow_drop_action}, "
        f"max_original_score_for_top1_change={max_original_score_for_top1_change}"
    )
    print("=" * 70)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    exp_tag = f"sdk_opus_{n}_offset{offset}"

    # Step 1: Build original predictions
    original_pred_path = RESULTS_DIR / "original_predictions_eval.csv"
    build_original_pred_csv(DEFAULT_INPUT, original_pred_path)

    # Step 2: Load mentions
    print(f"\nLoading {n} mentions from offset {offset}...")
    mentions, notes, total_rows = load_enriched_mentions(
        DEFAULT_INPUT, start_row=offset, batch_size=n,
    )
    print(f"  Loaded {len(mentions)} mentions from {len(notes)} notes")

    # Step 3: Configure agent
    config = RerankerConfig(
        model=model,
        backend=backend,
        top_k=top_k,
        concurrency=concurrency,
        max_tokens=max_tokens,
        thinking_budget=thinking_budget,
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

    # Step 4: Run reranking
    print(f"\nReranking {len(inputs)} mentions...")
    start_time = time.time()

    results = await agent.rerank_batch(
        inputs,
        concurrency=concurrency,
        progress_callback=lambda c, t: print(f"  Progress: {c}/{t}", end="\r"),
    )

    elapsed = time.time() - start_time
    per_mention = elapsed / len(results) if results else 0

    # Merge results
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

    print(f"\n\nReranking complete: {elapsed:.1f}s total, {per_mention:.1f}s/mention")
    print(f"  Changed top-1: {changed_count}/{len(results)} ({100*changed_count/len(results):.1f}%)")

    # Step 5: Save reranked output
    reranked_df = mentions_to_reranked_dataframe(
        mentions,
        allow_drop_action=allow_drop_action,
        max_original_score_for_top1_change=max_original_score_for_top1_change,
    )
    reranked_only_path = RESULTS_DIR / f"{exp_tag}_reranked_only.csv"
    reranked_df.to_csv(reranked_only_path, index=False)
    print(f"  Saved: {reranked_only_path}")

    # Confidence distribution
    print(f"\n  Confidence: {dict(reranked_df['rerank_confidence'].value_counts())}")

    # Step 6: Merged predictions
    merged_path = RESULTS_DIR / f"{exp_tag}_merged_predictions.csv"
    merge_reranked_with_original(reranked_df, original_pred_path, merged_path)

    # Step 7: Evaluate with report_utils metrics
    print("\n" + "=" * 70)
    print("EVALUATION (report_utils.py metrics)")
    print("=" * 70)

    gold = pd.read_csv(DEFAULT_GOLD)
    gold["note_id"] = gold["note_id"].astype(str)
    pred_notes = set(pd.read_csv(original_pred_path, dtype=str)["note_id"].unique())
    gold_filtered = gold[gold["note_id"].isin(pred_notes)].copy()

    before_df = pd.read_csv(original_pred_path)
    after_df = pd.read_csv(merged_path)

    metrics_before = compute_report_utils_metrics(before_df.copy(), gold_filtered.copy())
    metrics_after = compute_report_utils_metrics(after_df.copy(), gold_filtered.copy())

    print(f"\nGold mentions: {len(gold_filtered)}")
    print(f"\n{'Metric':<25} {'Before':>10} {'After':>10} {'Delta':>10}")
    print("-" * 55)
    for key in ["macro_iou", "linking_accuracy", "tp_full", "span_match_wrong_concept",
                 "span_precision", "span_recall", "span_f1"]:
        b = metrics_before.get(key, 0)
        a = metrics_after.get(key, 0)
        d = a - b
        sign = "+" if d > 0 else ""
        if isinstance(b, float):
            print(f"  {key:<23} {b:>10.4f} {a:>10.4f} {sign}{d:>9.4f}")
        else:
            print(f"  {key:<23} {b:>10} {a:>10} {sign}{d:>9}")

    # Per-mention analysis against gold
    gold_map = {}
    for _, row in gold_filtered.iterrows():
        key = (str(row["note_id"]), int(row["start"]), int(row["end"]))
        gold_map[key] = normalize_concept_id(row["concept_id"])

    improved = 0
    degraded = 0
    degraded_details = []
    improved_details = []
    for _, row in reranked_df[reranked_df["rerank_changed_top1"] == True].iterrows():
        key = (str(row["note_id"]), int(row["start"]), int(row["end"]))
        gold_cid = gold_map.get(key)
        if not gold_cid:
            continue
        orig = normalize_concept_id(row["original_concept_id"])
        new = normalize_concept_id(row["concept_id"])
        if orig == gold_cid and new != gold_cid:
            degraded += 1
            degraded_details.append({
                "mention": row["mention"], "gold": gold_cid,
                "was": orig, "now": new,
                "confidence": row.get("rerank_confidence", ""),
                "reasoning": str(row.get("rerank_reasoning", ""))[:150],
            })
        elif orig != gold_cid and new == gold_cid:
            improved += 1
            improved_details.append({
                "mention": row["mention"], "gold": gold_cid,
                "was": orig, "now": new,
                "confidence": row.get("rerank_confidence", ""),
            })

    print(f"\n--- Change Analysis ---")
    print(f"  Total top-1 changed: {changed_count}")
    print(f"  Correctly fixed (improved): {improved}")
    print(f"  Incorrectly changed (degraded): {degraded}")
    print(f"  Net impact: {improved - degraded:+d}")
    if changed_count:
        print(f"  Precision of changes: {improved/changed_count:.1%}")

    if degraded_details:
        print(f"\n  Degraded examples (first 5):")
        for d in degraded_details[:5]:
            print(f"    \"{d['mention']}\" [{d['confidence']}]: {d['was']} -> {d['now']} (gold={d['gold']})")
            print(f"      {d['reasoning']}")

    if improved_details:
        print(f"\n  Improved examples (first 5):")
        for d in improved_details[:5]:
            print(f"    \"{d['mention']}\" [{d['confidence']}]: {d['was']} -> {d['now']} (gold={d['gold']})")

    # Save report
    report = {
        "experiment": exp_tag,
        "config": {
            "n": n, "offset": offset, "backend": backend, "model": model,
            "concurrency": concurrency, "top_k": top_k,
            "max_tokens": max_tokens, "thinking_budget": thinking_budget,
        },
        "timing": {"total_s": elapsed, "per_mention_s": per_mention},
        "changes": {
            "total_changed": changed_count,
            "improved": improved, "degraded": degraded,
            "net": improved - degraded,
            "precision_of_changes": improved / changed_count if changed_count else 0,
        },
        "metrics_before": {k: round(v, 4) if isinstance(v, float) else v
                           for k, v in metrics_before.items()},
        "metrics_after": {k: round(v, 4) if isinstance(v, float) else v
                          for k, v in metrics_after.items()},
        "deltas": {k: round(metrics_after.get(k, 0) - metrics_before.get(k, 0), 4)
                   if isinstance(metrics_before.get(k, 0), float) else
                   metrics_after.get(k, 0) - metrics_before.get(k, 0)
                   for k in metrics_before},
    }

    report_path = RESULTS_DIR / f"{exp_tag}_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(f"\n  Report saved: {report_path}")

    return report


def main():
    parser = argparse.ArgumentParser(
        description="Reranking experiment with Claude Agent SDK (Opus + Thinking)"
    )
    parser.add_argument("--n", type=int, default=50, help="Number of mentions to rerank")
    parser.add_argument("--backend", default="claude_code_sdk",
        choices=["claude_code_sdk", "anthropic", "ollama", "nvidia", "openai"])
    parser.add_argument("--model", default="opus",
        help="Model name (default: opus). For SDK: opus, sonnet, haiku. For API: full model ID.")
    parser.add_argument("--concurrency", type=int, default=3,
        help="Parallel reranking calls (default: 3, keep low for Opus)")
    parser.add_argument("--offset", type=int, default=0, help="Row offset in CSV")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=16000,
        help="Max output tokens (default: 16000, must be > thinking-budget)")
    parser.add_argument("--thinking-budget", type=int, default=10000,
        help="Extended thinking budget (default: 10000)")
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
        allow_drop_action=args.allow_drop_action,
        max_original_score_for_top1_change=(
            None if args.max_original_score_for_top1_change < 0
            else args.max_original_score_for_top1_change
        ),
    ))


if __name__ == "__main__":
    main()
