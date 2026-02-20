#!/usr/bin/env python3
"""
Reranker Instruction Tuning: analyze predictions vs gold annotations to extract
natural language policies that improve reranker behaviour.

Two-phase protocol:
  Phase 1 — Per-prediction analysis (parallelized):
    For a sample of predictions, the LLM classifies error type and extracts
    a reusable policy. Gold concept is visible (this is a tuning step).

  Phase 2 — Aggregation:
    All raw insights are fed to the LLM to deduplicate, rank by frequency,
    and produce consolidated policies JSON.

The script is parameterized for any predictions+gold pair. Use train predictions
for real experiments (to avoid test set leakage). Test predictions for prototyping.

Usage:
    # Prototype with test set
    python run_instruction_tuning.py \\
        --predictions data/.../enriched.csv \\
        --gold data/test-set-gold-annotations/test_annotations_cleaned.csv \\
        --n 200 --backend anthropic --concurrency 10 \\
        --output-insights research/results/reranked/tuning_insights_raw.jsonl \\
        --output-policies research/results/reranked/tuning_policies.json \\
        --prompts-dir research/scripts/agentic_reranker/prompts
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional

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

from concept_id_verification_agent.agent import (
    LLMBackend,
    AnthropicBackend,
    OllamaBackend,
    NVIDIABackend,
    OpenAIBackend,
    GeminiBackend,
    extract_context,
    DEFAULT_MODEL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_NVIDIA_MODEL,
    DEFAULT_OPENAI_MODEL,
    DEFAULT_GEMINI_MODEL,
)
from agentic_reranker.agent import format_enriched_candidates
from agentic_reranker.local_cache import LocalJsonCache, hash_key
from agentic_reranker.prompts import load_prompt_template
from agentic_reranker.tools import TUNING_TOOL_DEFINITIONS, get_tuning_tool_handlers
from agentic_reranker.run_reranking import (
    _parse_synonyms,
    _parse_parents,
    _parse_relationships,
)
from eval_topk import normalize_concept_id


PROJECT_ROOT = SCRIPTS_DIR.parent.parent
DEFAULT_PREDICTIONS = (
    PROJECT_ROOT / "data" / "2026-02-16-run-output"
    / "merged_dict_gatortron_krissbert_linked_enriched.csv"
)
DEFAULT_GOLD = (
    PROJECT_ROOT / "data" / "test-set-gold-annotations"
    / "test_annotations_cleaned.csv"
)
RESULTS_DIR = PROJECT_ROOT / "research" / "results" / "reranked"
DEFAULT_CACHE_DIR = RESULTS_DIR / "cache" / "instruction_tuning"


# ============================================================================
# DATA PREPARATION
# ============================================================================


def load_prediction_gold_pairs(
    predictions_path: Path,
    gold_path: Path,
    n: Optional[int] = None,
    seed: int = 42,
) -> list[dict]:
    """Load and join predictions with gold annotations.

    Samples across all predictions (correct + incorrect) to get a balanced view.

    Returns list of dicts with keys:
        note_id, start, end, mention, entity_type, note_text,
        gold_concept_id, predicted_concept_id,
        gold_term, predicted_term, gold_rank,
        candidates (list of enriched candidate dicts)
    """
    pred_df = pd.read_csv(predictions_path, dtype=str)
    gold_df = pd.read_csv(gold_path, dtype=str)

    # Normalize types
    for df in [pred_df, gold_df]:
        df["note_id"] = df["note_id"].astype(str)
        df["start"] = pd.to_numeric(df["start"], errors="coerce").fillna(0).astype(int)
        df["end"] = pd.to_numeric(df["end"], errors="coerce").fillna(0).astype(int)

    gold_df["concept_id"] = gold_df["concept_id"].apply(normalize_concept_id)

    # Build gold lookup
    gold_map = {}
    for _, row in gold_df.iterrows():
        key = (str(row["note_id"]), int(row["start"]), int(row["end"]))
        gold_map[key] = {
            "concept_id": row["concept_id"],
            "mention": row.get("mention", ""),
        }

    # Build prediction pairs
    pairs = []
    for _, row in pred_df.iterrows():
        key = (str(row["note_id"]), int(row["start"]), int(row["end"]))
        gold = gold_map.get(key)

        # Parse candidates
        candidates = []
        cand_ids = str(row.get("concept_candidates", "")).split("|")
        cand_scores = str(row.get("candidate_scores", "")).split("|")
        cand_tags = str(row.get("candidate_semantic_tags", "")).split("|") if "candidate_semantic_tags" in pred_df.columns else []
        cand_fsns = str(row.get("candidate_fsns", "")).split("|")
        cand_synonyms = str(row.get("candidate_synonyms", "")).split("|") if "candidate_synonyms" in pred_df.columns else []
        cand_definitions = str(row.get("candidate_definitions", "")).split("|") if "candidate_definitions" in pred_df.columns else []
        cand_parents = str(row.get("candidate_parents", "")).split("|") if "candidate_parents" in pred_df.columns else []
        cand_relationships = str(row.get("candidate_relationships", "")).split("|") if "candidate_relationships" in pred_df.columns else []

        for i, cid in enumerate(cand_ids):
            cid = cid.strip()
            if not cid:
                continue
            score = float(cand_scores[i]) if i < len(cand_scores) and cand_scores[i].strip() else 0.0
            tag = cand_tags[i].strip() if i < len(cand_tags) else ""
            fsn = cand_fsns[i].strip() if i < len(cand_fsns) else None

            candidates.append({
                "concept_id": cid,
                "score": score,
                "term": fsn,
                "fsn": fsn if fsn and fsn != "nan" else None,
                "semantic_tag": tag if tag != "nan" else "",
                "synonyms": _parse_synonyms(cand_synonyms[i]) if i < len(cand_synonyms) else [],
                "definition": (cand_definitions[i].strip() if i < len(cand_definitions) else ""),
                "parents": _parse_parents(cand_parents[i]) if i < len(cand_parents) else [],
                "relationships": _parse_relationships(cand_relationships[i]) if i < len(cand_relationships) else [],
            })

        candidates.sort(key=lambda x: x["score"], reverse=True)

        predicted_cid = normalize_concept_id(candidates[0]["concept_id"]) if candidates else ""
        predicted_term = candidates[0].get("fsn", "") if candidates else ""

        # Gold rank: where is the gold concept in the candidate list?
        gold_rank = None
        gold_concept_id = gold["concept_id"] if gold else ""
        gold_term = ""
        if gold:
            for i, c in enumerate(candidates, 1):
                if normalize_concept_id(c["concept_id"]) == gold_concept_id:
                    gold_rank = i
                    gold_term = c.get("fsn", "")
                    break

        pairs.append({
            "note_id": str(row["note_id"]),
            "start": int(row["start"]),
            "end": int(row["end"]),
            "mention": str(row.get("mention", "")),
            "entity_type": str(row.get("section", "")) if "section" in pred_df.columns else "",
            "note_text": str(row.get("note_text", "")),
            "gold_concept_id": gold_concept_id,
            "gold_term": gold_term,
            "predicted_concept_id": predicted_cid,
            "predicted_term": predicted_term,
            "gold_rank": gold_rank,
            "has_gold": gold is not None,
            "candidates": candidates,
        })

    # Sample if requested
    if n and n < len(pairs):
        import random
        random.seed(seed)
        pairs = random.sample(pairs, n)

    return pairs


# ============================================================================
# PHASE 1: PER-PREDICTION ANALYSIS
# ============================================================================


async def analyze_prediction(
    pair: dict,
    backend: LLMBackend,
    system_prompt: str,
    user_template: str,
    cache: Optional[LocalJsonCache] = None,
) -> Optional[dict]:
    """Analyze a single prediction against gold and extract insight."""
    if not pair["candidates"]:
        return None

    left_ctx, right_ctx = extract_context(
        pair["note_text"], pair["start"], pair["end"]
    )

    try:
        candidates_text = format_enriched_candidates(pair["candidates"], limit=5)
    except ValueError:
        return None

    user_message = user_template.format(
        mention=pair["mention"],
        note_id=pair["note_id"],
        start=pair["start"],
        end=pair["end"],
        entity_type=pair["entity_type"] or "Unknown",
        left_context=left_ctx,
        right_context=right_ctx,
        gold_concept_id=pair["gold_concept_id"],
        gold_term=pair["gold_term"] or "(not in candidates)",
        predicted_concept_id=pair["predicted_concept_id"],
        predicted_term=pair["predicted_term"],
        gold_rank=pair["gold_rank"] or "None (not in candidates)",
        candidates_text=candidates_text,
    )

    cache_key: Optional[str] = None
    if cache is not None:
        cache_key = hash_key(
            {
                "version": 1,
                "task": "instruction_tuning_phase1",
                "backend": backend.__class__.__name__,
                "model": getattr(backend, "model", None),
                "system_prompt": system_prompt,
                "user_message": user_message,
            }
        )
        cached = cache.get(cache_key)
        if cached and isinstance(cached.get("result"), dict):
            return cached["result"]

    handlers = get_tuning_tool_handlers()
    messages: list[dict] = [{"role": "user", "content": user_message}]

    for turn in range(3):
        stop_reason, content_blocks = await backend.chat(
            messages=messages,
            tools=TUNING_TOOL_DEFINITIONS,
            system=system_prompt,
        )

        for block in content_blocks:
            if block.get("type") == "tool_use" and block["name"] == "submit_insight":
                result = handlers.execute("submit_insight", block["input"])
                final_result = {
                    **result,
                    "note_id": pair["note_id"],
                    "start": pair["start"],
                    "end": pair["end"],
                    "mention": pair["mention"],
                    "gold_concept_id": pair["gold_concept_id"],
                    "predicted_concept_id": pair["predicted_concept_id"],
                    "has_gold": pair["has_gold"],
                }
                if cache is not None and cache_key is not None:
                    cache.set(cache_key, {"result": final_result})
                return final_result

        # Prompt to call tool
        if stop_reason == "end_turn":
            messages.append({"role": "assistant", "content": content_blocks})
            messages.append({
                "role": "user",
                "content": "You MUST call submit_insight with your analysis.",
            })

    return None


async def run_phase1(
    pairs: list[dict],
    backend: LLMBackend,
    concurrency: int = 10,
    prompts_dir: Optional[Path] = None,
    cache: Optional[LocalJsonCache] = None,
) -> list[dict]:
    """Run Phase 1: analyze all predictions in parallel."""
    system_prompt = load_prompt_template("tuning_system_prompt", prompts_dir=prompts_dir)
    user_template = load_prompt_template("tuning_user_prompt", prompts_dir=prompts_dir)

    semaphore = asyncio.Semaphore(concurrency)
    results: list[dict] = []
    completed = 0

    async def analyze_with_semaphore(pair: dict) -> Optional[dict]:
        nonlocal completed
        async with semaphore:
            result = await analyze_prediction(
                pair, backend, system_prompt, user_template, cache=cache
            )
            completed += 1
            if completed % 10 == 0:
                print(f"  Phase 1 progress: {completed}/{len(pairs)}", end="\r")
            return result

    tasks = [analyze_with_semaphore(p) for p in pairs]
    raw_results = await asyncio.gather(*tasks)

    for r in raw_results:
        if r is not None:
            results.append(r)

    print(f"\n  Phase 1 complete: {len(results)} insights from {len(pairs)} predictions")
    return results


# ============================================================================
# PHASE 2: AGGREGATION
# ============================================================================


async def run_phase2(
    insights: list[dict],
    backend: LLMBackend,
    prompts_dir: Optional[Path] = None,
    cache: Optional[LocalJsonCache] = None,
) -> dict:
    """Run Phase 2: aggregate insights into consolidated policies."""
    agg_template = load_prompt_template("tuning_aggregation_prompt", prompts_dir=prompts_dir)

    # Format insights for the prompt
    insight_lines = []
    for i, ins in enumerate(insights, 1):
        insight_lines.append(
            f"{i}. error_type={ins.get('error_type')}, "
            f"category={ins.get('policy_category')}, "
            f"confidence={ins.get('confidence')}\n"
            f"   root_cause: {ins.get('root_cause', '')}\n"
            f"   policy: {ins.get('policy', '')}"
        )

    insights_text = "\n\n".join(insight_lines)
    user_message = agg_template.format(
        n_insights=len(insights),
        insights_text=insights_text,
    )

    cache_key: Optional[str] = None
    if cache is not None:
        cache_key = hash_key(
            {
                "version": 1,
                "task": "instruction_tuning_phase2",
                "backend": backend.__class__.__name__,
                "model": getattr(backend, "model", None),
                "user_message": user_message,
            }
        )
        cached = cache.get(cache_key)
        if cached and isinstance(cached.get("result"), dict):
            return cached["result"]

    messages: list[dict] = [{"role": "user", "content": user_message}]

    stop_reason, content_blocks = await backend.chat(
        messages=messages,
        tools=[],
        system="You are a JSON generator. Output only valid JSON.",
    )

    # Extract JSON from response
    for block in content_blocks:
        if block.get("type") == "text":
            text = block["text"].strip()
            # Try to extract JSON
            if text.startswith("{"):
                try:
                    parsed = json.loads(text)
                    if cache is not None and cache_key is not None:
                        cache.set(cache_key, {"result": parsed})
                    return parsed
                except json.JSONDecodeError:
                    pass
            # Try to find JSON in code block
            if "```json" in text:
                json_str = text.split("```json")[1].split("```")[0].strip()
                try:
                    parsed = json.loads(json_str)
                    if cache is not None and cache_key is not None:
                        cache.set(cache_key, {"result": parsed})
                    return parsed
                except json.JSONDecodeError:
                    pass
            if "```" in text:
                json_str = text.split("```")[1].split("```")[0].strip()
                try:
                    parsed = json.loads(json_str)
                    if cache is not None and cache_key is not None:
                        cache.set(cache_key, {"result": parsed})
                    return parsed
                except json.JSONDecodeError:
                    pass

    print("WARNING: Could not parse aggregation response as JSON", file=sys.stderr)
    return {"policies": [], "error_distribution": {}}


# ============================================================================
# MAIN
# ============================================================================


async def run_instruction_tuning(
    predictions_path: Path,
    gold_path: Path,
    n: int = 200,
    backend_name: str = "anthropic",
    model: Optional[str] = None,
    concurrency: int = 10,
    max_tokens: int = 4096,
    output_insights: Optional[Path] = None,
    output_policies: Optional[Path] = None,
    prompts_dir: Optional[Path] = None,
    seed: int = 42,
    cache_dir: Optional[Path] = DEFAULT_CACHE_DIR,
) -> dict:
    """Run the full instruction tuning pipeline."""
    print("=" * 70)
    print("RERANKER INSTRUCTION TUNING")
    print(f"  Predictions: {predictions_path}")
    print(f"  Gold: {gold_path}")
    print(f"  Sample size: {n}")
    print(f"  Backend: {backend_name}, Model: {model or 'default'}")
    print(f"  Concurrency: {concurrency}")
    if cache_dir:
        print(f"  Cache dir: {cache_dir}")
    print("=" * 70)

    # Initialize backend
    if backend_name == "anthropic":
        resolved_model = model or os.environ.get("ANTHROPIC_MODEL") or DEFAULT_MODEL
        backend: LLMBackend = AnthropicBackend(
            model=resolved_model,
            max_tokens=max_tokens,
        )
    elif backend_name == "ollama":
        resolved_model = model or DEFAULT_OLLAMA_MODEL
        backend = OllamaBackend(model=resolved_model)
    elif backend_name == "nvidia":
        resolved_model = model or DEFAULT_NVIDIA_MODEL
        backend = NVIDIABackend(model=resolved_model)
    elif backend_name == "openai":
        resolved_model = model or DEFAULT_OPENAI_MODEL
        backend = OpenAIBackend(model=resolved_model)
    elif backend_name == "gemini":
        resolved_model = model or os.environ.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
        backend = GeminiBackend(model=resolved_model)
    else:
        raise ValueError(
            f"Unknown backend: {backend_name}. "
            "Use anthropic, ollama, nvidia, openai, or gemini."
        )

    print(f"  Using model: {resolved_model}")

    cache: Optional[LocalJsonCache] = None
    if cache_dir is not None:
        cache = LocalJsonCache(cache_dir)

    # Load data
    print("\nLoading prediction-gold pairs...")
    pairs = load_prediction_gold_pairs(predictions_path, gold_path, n=n, seed=seed)
    print(f"  Loaded {len(pairs)} pairs")

    with_gold = sum(1 for p in pairs if p["has_gold"])
    without_gold = len(pairs) - with_gold
    print(f"  With gold annotation: {with_gold}, Without: {without_gold}")

    # Phase 1
    print("\n--- Phase 1: Per-prediction analysis ---")
    start_time = time.time()
    insights = await run_phase1(
        pairs,
        backend,
        concurrency=concurrency,
        prompts_dir=prompts_dir,
        cache=cache,
    )
    phase1_time = time.time() - start_time
    print(f"  Phase 1 time: {phase1_time:.1f}s ({phase1_time/len(pairs):.1f}s/prediction)")

    # Save raw insights
    if output_insights:
        output_insights.parent.mkdir(parents=True, exist_ok=True)
        with open(output_insights, "w") as f:
            for ins in insights:
                f.write(json.dumps(ins) + "\n")
        print(f"  Raw insights saved: {output_insights}")

    # Error distribution from Phase 1
    error_dist = {}
    for ins in insights:
        et = ins.get("error_type", "unknown")
        error_dist[et] = error_dist.get(et, 0) + 1
    print(f"\n  Error distribution: {error_dist}")

    # Phase 2
    print("\n--- Phase 2: Aggregation ---")
    start_time = time.time()
    policies = await run_phase2(
        insights,
        backend,
        prompts_dir=prompts_dir,
        cache=cache,
    )
    phase2_time = time.time() - start_time
    print(f"  Phase 2 time: {phase2_time:.1f}s")
    print(f"  Policies extracted: {len(policies.get('policies', []))}")

    # Save policies
    if output_policies:
        output_policies.parent.mkdir(parents=True, exist_ok=True)
        output_policies.write_text(json.dumps(policies, indent=2))
        print(f"  Policies saved: {output_policies}")

    # Summary
    print("\n" + "=" * 70)
    print("INSTRUCTION TUNING SUMMARY")
    print("=" * 70)
    print(f"  Predictions analyzed: {len(pairs)}")
    print(f"  Insights extracted: {len(insights)}")
    print(f"  Policies consolidated: {len(policies.get('policies', []))}")
    print(f"  Total time: {phase1_time + phase2_time:.1f}s")

    if policies.get("policies"):
        print("\n  Top policies:")
        for p in policies["policies"][:10]:
            print(f"    [{p.get('id')}] ({p.get('category')}, freq={p.get('frequency')})")
            print(f"      {p.get('rule', '')[:120]}")

    return policies


def main():
    parser = argparse.ArgumentParser(
        description="Reranker instruction tuning: extract policies from prediction analysis"
    )
    parser.add_argument(
        "--predictions", type=Path, default=DEFAULT_PREDICTIONS,
        help="Path to enriched predictions CSV",
    )
    parser.add_argument(
        "--gold", type=Path, default=DEFAULT_GOLD,
        help="Path to gold annotations CSV",
    )
    parser.add_argument("--n", type=int, default=200, help="Number of predictions to sample")
    parser.add_argument(
        "--backend", default="anthropic",
        choices=["anthropic", "ollama", "nvidia", "openai", "gemini"],
    )
    parser.add_argument("--model", default=None, help="Model name")
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-insights", type=Path,
        default=RESULTS_DIR / "tuning_insights_raw.jsonl",
    )
    parser.add_argument(
        "--output-policies", type=Path,
        default=RESULTS_DIR / "tuning_policies.json",
    )
    parser.add_argument(
        "--prompts-dir", type=Path, default=None,
        help="Override prompt templates directory",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Local cache directory for phase outputs (set --no-cache to disable)",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable local file cache",
    )
    args = parser.parse_args()

    asyncio.run(run_instruction_tuning(
        predictions_path=args.predictions,
        gold_path=args.gold,
        n=args.n,
        backend_name=args.backend,
        model=args.model,
        concurrency=args.concurrency,
        max_tokens=args.max_tokens,
        output_insights=args.output_insights,
        output_policies=args.output_policies,
        prompts_dir=args.prompts_dir,
        seed=args.seed,
        cache_dir=None if args.no_cache else args.cache_dir,
    ))


if __name__ == "__main__":
    main()
