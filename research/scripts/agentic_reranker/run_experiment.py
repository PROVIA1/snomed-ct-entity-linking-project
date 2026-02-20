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
import hashlib
import json
import os
import re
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


def _slugify_experiment_name(name: str) -> str:
    """Convert an arbitrary experiment name into a filesystem-safe tag."""
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name).strip())
    return slug.strip("_") or "experiment"


def _resolve_original_pred_path(input_path: Path, results_dir: Path) -> Path:
    """Pick a stable original-predictions path for the given input file."""
    if input_path == DEFAULT_INPUT and results_dir == RESULTS_DIR:
        return results_dir / "original_predictions_eval.csv"

    resolved = str(input_path.resolve(strict=False))
    digest = hashlib.sha1(resolved.encode("utf-8")).hexdigest()[:10]
    stem = _slugify_experiment_name(input_path.stem)
    return results_dir / f"{stem}_{digest}_original_predictions_eval.csv"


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


def compute_report_utils_metrics(pred_df: pd.DataFrame, gold_df: pd.DataFrame) -> dict:
    """Compute evaluation metrics using the canonical report_utils implementation."""
    from evaluation.report_utils import (
        compute_iou_metrics,
        compute_span_metrics,
        compute_linking_metrics,
        compute_combined_metrics,
    )

    for df in [pred_df, gold_df]:
        df["note_id"] = df["note_id"].astype(str)
        df["start"] = df["start"].astype(int)
        df["end"] = df["end"].astype(int)
        df["concept_id"] = pd.to_numeric(df["concept_id"], errors="coerce").fillna(0).astype("int64")

    iou = compute_iou_metrics(pred_df, gold_df)
    span = compute_span_metrics(pred_df, gold_df)
    link = compute_linking_metrics(pred_df, gold_df)
    comb = compute_combined_metrics(pred_df, gold_df)
    return {**iou, **span, **link, **comb}


def summarize_effective_top1_changes(
    reranked_df: pd.DataFrame,
    before_df: pd.DataFrame,
    after_df: pd.DataFrame,
    gold_df: pd.DataFrame,
) -> dict:
    """Break down all effective top-1 changes into outcome categories.

    Categories are mutually exclusive and sum to effective_top1_changed:
    - non_gold_span: changed prediction span does not exist in gold
    - improved: gold concept rank improved
    - degraded: gold concept rank worsened
    - unchanged: gold concept rank unchanged (includes wrong->wrong)
    """
    if "rerank_changed_top1" not in reranked_df.columns:
        return {
            "effective_top1_changed": 0,
            "on_gold_spans": 0,
            "non_gold_spans": 0,
            "improved": 0,
            "degraded": 0,
            "unchanged": 0,
            "wrong_to_wrong": 0,
            "net_improved_minus_degraded": 0,
        }

    changed_mask = (
        reranked_df["rerank_changed_top1"]
        .astype(str)
        .str.strip()
        .str.lower()
        .eq("true")
    )
    changed_df = reranked_df[changed_mask].copy()

    before_map = {}
    for r in before_df.itertuples(index=False):
        key = (str(r.note_id), int(r.start), int(r.end))
        row_dict = r._asdict() if hasattr(r, "_asdict") else dict(zip(before_df.columns, r))
        cands = parse_candidates(row_dict)
        if cands and (key not in before_map or len(cands) > len(before_map[key])):
            before_map[key] = cands

    after_map = {}
    for r in after_df.itertuples(index=False):
        key = (str(r.note_id), int(r.start), int(r.end))
        row_dict = r._asdict() if hasattr(r, "_asdict") else dict(zip(after_df.columns, r))
        cands = parse_candidates(row_dict)
        if cands and (key not in after_map or len(cands) > len(after_map[key])):
            after_map[key] = cands

    gold_map = {}
    for g in gold_df.itertuples(index=False):
        key = (str(g.note_id), int(g.start), int(g.end))
        gold_map[key] = normalize_concept_id(g.concept_id)

    improved = 0
    degraded = 0
    unchanged = 0
    wrong_to_wrong = 0
    non_gold_spans = 0

    def _rank(cands: list[str], gold_cid: str) -> int | None:
        for i, cid in enumerate(cands, start=1):
            if cid == gold_cid:
                return i
        return None

    for r in changed_df.itertuples(index=False):
        key = (str(r.note_id), int(r.start), int(r.end))
        gold_cid = gold_map.get(key)
        if not gold_cid:
            non_gold_spans += 1
            continue

        before_rank = _rank(before_map.get(key, []), gold_cid)
        after_rank = _rank(after_map.get(key, []), gold_cid)

        if after_rank is not None and (before_rank is None or after_rank < before_rank):
            improved += 1
        elif before_rank is not None and (after_rank is None or after_rank > before_rank):
            degraded += 1
        else:
            unchanged += 1
            if before_rank is None and after_rank is None:
                wrong_to_wrong += 1

    on_gold = improved + degraded + unchanged

    return {
        "effective_top1_changed": int(len(changed_df)),
        "on_gold_spans": int(on_gold),
        "non_gold_spans": int(non_gold_spans),
        "improved": int(improved),
        "degraded": int(degraded),
        "unchanged": int(unchanged),
        "wrong_to_wrong": int(wrong_to_wrong),
        "net_improved_minus_degraded": int(improved - degraded),
    }


async def run_experiment(
    n: int = 500,
    backend: str = "anthropic",
    model: str | None = None,
    concurrency: int = 10,
    offset: int = 0,
    top_k: int = 5,
    context_window_chars: int = 120,
    system_prompt_max_chars: int = 20000,
    max_tokens: int = 4096,
    thinking_budget: int = 0,
    policies_path: Path | None = None,
    allow_drop_action: bool = False,
    max_original_score_for_top1_change: float | None = 0.986,
    max_top1_gap_for_change: float | None = None,
    min_confidence_for_top1_change: str | None = "high",
    apply_non_top1_reorders: bool = False,
    rerank_score_threshold: float | None = None,
    input_path: Path = DEFAULT_INPUT,
    gold_path: Path = DEFAULT_GOLD,
    results_dir: Path = RESULTS_DIR,
    original_pred_path: Path | None = None,
    experiment_name: str | None = None,
) -> dict:
    """Run the full reranking experiment with evaluation."""
    print("=" * 70)
    print(f"RERANKING EXPERIMENT: {n} mentions")
    print(f"Backend: {backend}, Model: {model or 'env/default'}")
    print(f"Concurrency: {concurrency}, Top-K: {top_k}")
    print(f"Context window (chars/side): {context_window_chars}")
    print(f"System prompt cap (chars): {system_prompt_max_chars}")
    print(f"Offset: {offset}")
    print(
        "Guardrails: "
        f"allow_drop_action={allow_drop_action}, "
        f"max_original_score_for_top1_change={max_original_score_for_top1_change}, "
        f"max_top1_gap_for_change={max_top1_gap_for_change}, "
        f"min_confidence_for_top1_change={min_confidence_for_top1_change}, "
        f"apply_non_top1_reorders={apply_non_top1_reorders}"
    )
    print(f"Rerank score threshold: {rerank_score_threshold}")
    print("=" * 70)

    results_dir.mkdir(parents=True, exist_ok=True)
    exp_tag = (
        _slugify_experiment_name(experiment_name)
        if experiment_name
        else f"exp_{n}_offset{offset}"
    )

    # Step 1: Build original predictions in eval format
    if original_pred_path is None:
        original_pred_path = _resolve_original_pred_path(input_path, results_dir)
    build_original_pred_csv(input_path, original_pred_path)

    # Step 2: Load mentions
    print(f"\nLoading {n} mentions from offset {offset}...")
    mentions, notes, total_rows = load_enriched_mentions(
        input_path, start_row=offset, batch_size=n,
    )
    print(f"  Loaded {len(mentions)} mentions from {len(notes)} notes")
    print(f"  Total rows in CSV: {total_rows}")

    # Step 3: Configure and run reranker
    config = RerankerConfig(
        model=model,
        backend=backend,
        top_k=top_k,
        context_window_chars=context_window_chars,
        system_prompt_max_chars=system_prompt_max_chars,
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
    input_indices: list[int] = []
    for i, m in enumerate(mentions):
        if (
            rerank_score_threshold is not None
            and float(m.get("top_score", 0) or 0) > rerank_score_threshold
        ):
            continue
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
        input_indices.append(i)

    print(
        f"  Selected for reranking: {len(inputs)}/{len(mentions)} "
        f"({(100 * len(inputs) / len(mentions)) if mentions else 0:.1f}%)"
    )

    # Run reranking
    print(f"\nReranking {len(inputs)} mentions (concurrency={concurrency})...")
    start_time = time.time()

    if inputs:
        results = await agent.rerank_batch(
            inputs,
            concurrency=concurrency,
            progress_callback=lambda c, t: print(f"  Progress: {c}/{t}", end="\r"),
        )
    else:
        results = []

    elapsed = time.time() - start_time
    per_mention = elapsed / len(results) if results else 0
    total_input_tokens = sum(r.input_tokens for r in results)
    total_output_tokens = sum(r.output_tokens for r in results)
    total_estimated_cost_usd = sum(r.estimated_cost_usd for r in results)

    # Merge results into mentions
    changed_count = 0
    changed_any_count = 0
    dropped_count = 0
    modified_count = 0
    for idx, result in zip(input_indices, results):
        mentions[idx]["reranking"] = {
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
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "estimated_cost_usd": result.estimated_cost_usd,
        }
        if result.reranked_top1 != result.original_top1:
            changed_count += 1
        if result.changed:
            changed_any_count += 1
        if result.dropped:
            dropped_count += 1
        if result.action == "modify_span":
            modified_count += 1

    print(f"\n\nReranking complete:")
    print(f"  Time: {elapsed:.1f}s total, {per_mention:.1f}s/mention")
    print(f"  Usage tokens: input={total_input_tokens}, output={total_output_tokens}")
    print(f"  Estimated cost (USD): ${total_estimated_cost_usd:.4f}")
    print(f"  Changed any action: {changed_any_count}/{len(results)} ({(100*changed_any_count/len(results)) if results else 0:.1f}%)")
    if results:
        print(f"  Changed top-1: {changed_count}/{len(results)} ({100*changed_count/len(results):.1f}%)")
    else:
        print("  Changed top-1: 0/0 (0.0%)")

    # Step 4: Save reranked output
    reranked_df = mentions_to_reranked_dataframe(
        mentions,
        allow_drop_action=allow_drop_action,
        max_original_score_for_top1_change=max_original_score_for_top1_change,
        max_top1_gap_for_change=max_top1_gap_for_change,
        min_confidence_for_top1_change=min_confidence_for_top1_change,
        apply_non_top1_reorders=apply_non_top1_reorders,
    )
    reranked_only_path = results_dir / f"{exp_tag}_reranked_only.csv"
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
    merged_path = results_dir / f"{exp_tag}_merged_predictions.csv"
    merge_reranked_with_original(reranked_df, original_pred_path, merged_path)

    # Step 6: Evaluate
    print("\n" + "=" * 70)
    print("EVALUATION")
    print("=" * 70)

    # Run eval_diff (Recall@K and MRR before vs after)
    diff_report_path = results_dir / f"{exp_tag}_diff_report.json"
    report = run_diff(
        before_path=original_pred_path,
        after_path=merged_path,
        gold_path=gold_path,
        output_path=diff_report_path,
    )

    # Canonical IoU evaluation (report_utils.py, same metric family as official reporting)
    before_eval_df = pd.read_csv(original_pred_path, dtype=str)
    after_eval_df = pd.read_csv(merged_path, dtype=str)
    gold_eval_df = pd.read_csv(gold_path, dtype=str)
    pred_notes = set(before_eval_df["note_id"].astype(str).unique())
    gold_eval_df = gold_eval_df[gold_eval_df["note_id"].astype(str).isin(pred_notes)].copy()

    report_utils_before = compute_report_utils_metrics(
        before_eval_df.copy(),
        gold_eval_df.copy(),
    )
    report_utils_after = compute_report_utils_metrics(
        after_eval_df.copy(),
        gold_eval_df.copy(),
    )

    report_utils_deltas = {
        k: report_utils_after.get(k, 0) - report_utils_before.get(k, 0)
        for k in [
            "macro_iou",
            "linking_accuracy",
            "span_precision",
            "span_recall",
            "span_f1",
            "tp_full",
            "span_match_wrong_concept",
        ]
    }

    print("\nReport-utils IoU summary:")
    print(
        "  macro_iou: "
        f"{report_utils_before['macro_iou']:.6f} -> "
        f"{report_utils_after['macro_iou']:.6f} "
        f"({report_utils_deltas['macro_iou']:+.6f})"
    )
    print(
        "  linking_accuracy: "
        f"{report_utils_before['linking_accuracy']:.6f} -> "
        f"{report_utils_after['linking_accuracy']:.6f} "
        f"({report_utils_deltas['linking_accuracy']:+.6f})"
    )

    change_outcomes = summarize_effective_top1_changes(
        reranked_df=reranked_df,
        before_df=before_eval_df,
        after_df=after_eval_df,
        gold_df=gold_eval_df,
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
        print(
            "  Effective change outcomes: "
            f"gold improved={change_outcomes['improved']}, "
            f"gold degraded={change_outcomes['degraded']}, "
            f"gold unchanged={change_outcomes['unchanged']}, "
            f"non-gold spans={change_outcomes['non_gold_spans']}"
        )
    print(f"  Time: {elapsed:.1f}s ({per_mention:.1f}s/mention)")
    print(f"  Estimated cost (USD): ${total_estimated_cost_usd:.4f}")
    print(f"  Token usage: input={total_input_tokens}, output={total_output_tokens}")

    for metric in ["precision", "recall", "f1"]:
        delta = after_prf[metric] - before_prf[metric]
        sign = "+" if delta > 0 else ""
        print(f"  {metric.capitalize()}@1: {before_prf[metric]:.4f} -> {after_prf[metric]:.4f} ({sign}{delta:.4f})")

    metrics_path = results_dir / f"{exp_tag}_metrics.json"
    metrics_payload = {
        "experiment": exp_tag,
        "config": {
            "n": n,
            "offset": offset,
            "backend": backend,
            "model": agent.model,
            "concurrency": concurrency,
            "top_k": top_k,
            "context_window_chars": context_window_chars,
            "system_prompt_max_chars": system_prompt_max_chars,
            "max_tokens": max_tokens,
            "thinking_budget": thinking_budget,
            "policies_path": str(policies_path) if policies_path else None,
            "allow_drop_action": allow_drop_action,
            "max_original_score_for_top1_change": max_original_score_for_top1_change,
            "max_top1_gap_for_change": max_top1_gap_for_change,
            "min_confidence_for_top1_change": min_confidence_for_top1_change,
            "apply_non_top1_reorders": apply_non_top1_reorders,
            "rerank_score_threshold": rerank_score_threshold,
        },
        "timing": {
            "total_seconds": elapsed,
            "seconds_per_reranked_mention": per_mention,
        },
        "usage": {
            "input_tokens": total_input_tokens,
            "output_tokens": total_output_tokens,
            "estimated_cost_usd": total_estimated_cost_usd,
        },
        "changes": {
            "raw_top1_changed": changed_count,
            "raw_any_changed": changed_any_count,
            "effective_top1_changed": int(reranked_df["rerank_changed_top1"].sum())
            if "rerank_changed_top1" in reranked_df.columns else changed_count,
            "dropped_raw": dropped_count,
            "modified_span_raw": modified_count,
        },
        "prf_before": before_prf,
        "prf_after": after_prf,
        "report_utils_before": {
            k: report_utils_before.get(k)
            for k in [
                "macro_iou",
                "linking_accuracy",
                "span_precision",
                "span_recall",
                "span_f1",
                "tp_full",
                "span_match_wrong_concept",
                "num_classes",
                "num_classes_with_iou",
            ]
        },
        "report_utils_after": {
            k: report_utils_after.get(k)
            for k in [
                "macro_iou",
                "linking_accuracy",
                "span_precision",
                "span_recall",
                "span_f1",
                "tp_full",
                "span_match_wrong_concept",
                "num_classes",
                "num_classes_with_iou",
            ]
        },
        "report_utils_deltas": report_utils_deltas,
        "effective_change_outcomes": change_outcomes,
        "deltas": report.get("deltas", {}),
        "paths": {
            "reranked_only": str(reranked_only_path),
            "merged_predictions": str(merged_path),
            "diff_report": str(diff_report_path),
            "original_predictions": str(original_pred_path),
            "metrics_json": str(metrics_path),
        },
    }
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print(f"  Metrics JSON: {metrics_path}")
    print(f"\n  Diff report: {diff_report_path}")
    print(f"  Merged predictions: {merged_path}")
    return metrics_payload


def main():
    parser = argparse.ArgumentParser(description="Reranking experiment with evaluation")
    parser.add_argument("--n", type=int, default=500, help="Number of mentions to rerank")
    parser.add_argument("--backend", default="anthropic",
        choices=["claude_code_sdk", "anthropic", "ollama", "nvidia", "openai", "gemini"])
    parser.add_argument("--model", default=None, help="Model name")
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--offset", type=int, default=0, help="Row offset in CSV")
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"Enriched Stage 2 input CSV (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--gold",
        type=Path,
        default=DEFAULT_GOLD,
        help=f"Gold annotations CSV for evaluation (default: {DEFAULT_GOLD})",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=RESULTS_DIR,
        help=f"Directory for experiment outputs (default: {RESULTS_DIR})",
    )
    parser.add_argument(
        "--original-predictions",
        type=Path,
        default=None,
        help=(
            "Optional path for eval-formatted baseline predictions CSV. "
            "If omitted, a stable per-input cache path is used."
        ),
    )
    parser.add_argument(
        "--experiment-name",
        default=None,
        help="Optional explicit experiment tag used in output filenames.",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--context-window-chars",
        type=int,
        default=120,
        help="Characters of left/right context around mention (default: 120).",
    )
    parser.add_argument(
        "--system-prompt-max-chars",
        type=int,
        default=20000,
        help="Maximum system prompt size in characters (default: 20000).",
    )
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
    parser.add_argument(
        "--max-top1-gap-for-change",
        type=float,
        default=-1.0,
        help=(
            "Only keep top-1 changes when (original top1 score - top2 score) is <= this threshold. "
            "Use a negative value to disable."
        ),
    )
    parser.add_argument(
        "--min-confidence-for-top1-change",
        default="high",
        choices=["low", "medium", "high"],
        help="Only keep top-1 changes at or above this confidence level.",
    )
    parser.add_argument(
        "--apply-non-top1-reorders",
        action="store_true",
        help="Allow candidate reorder changes when top-1 is unchanged (default: disabled).",
    )
    parser.add_argument(
        "--rerank-score-threshold",
        type=float,
        default=None,
        help="Only send mentions to LLM when original top score is <= this threshold (cost control).",
    )
    args = parser.parse_args()

    asyncio.run(run_experiment(
        n=args.n,
        backend=args.backend,
        model=args.model,
        concurrency=args.concurrency,
        offset=args.offset,
        top_k=args.top_k,
        context_window_chars=args.context_window_chars,
        system_prompt_max_chars=args.system_prompt_max_chars,
        max_tokens=args.max_tokens,
        thinking_budget=args.thinking_budget,
        policies_path=args.policies,
        allow_drop_action=args.allow_drop_action,
        max_original_score_for_top1_change=(
            None if args.max_original_score_for_top1_change < 0
            else args.max_original_score_for_top1_change
        ),
        max_top1_gap_for_change=(
            None if args.max_top1_gap_for_change < 0
            else args.max_top1_gap_for_change
        ),
        min_confidence_for_top1_change=args.min_confidence_for_top1_change,
        apply_non_top1_reorders=args.apply_non_top1_reorders,
        rerank_score_threshold=args.rerank_score_threshold,
        input_path=args.input,
        gold_path=args.gold,
        results_dir=args.results_dir,
        original_pred_path=args.original_predictions,
        experiment_name=args.experiment_name,
    ))


if __name__ == "__main__":
    main()
