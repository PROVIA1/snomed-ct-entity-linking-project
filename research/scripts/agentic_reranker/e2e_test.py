#!/usr/bin/env python3
"""
End-to-end test of the agentic reranker on real data.

Reads a small sample from the Stage 2 enriched CSV and runs the reranker,
printing detailed output for each mention.

The enriched CSV provides ALL data needed for reranking:
- candidate_fsns: Fully Specified Names
- candidate_synonyms: Alternative terms (;; delimited within each candidate)
- candidate_definitions: Text definitions (often empty)
- candidate_parents: Parent concepts (;; delimited, format: concept_id:term)
- candidate_relationships: Defining relationships (;; delimited)

No external SNOMED tools are called. The agent gets all info in the prompt.

Usage:
    python e2e_test.py [--n 5] [--backend anthropic] [--concurrency 3] [--offset 0]
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

import pandas as pd

# Load .env.local for API keys
_PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
_env_local = _PROJECT_ROOT / ".env.local"
if _env_local.exists():
    import os
    for line in _env_local.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip())

# Add parent directory to path
SCRIPTS_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(SCRIPTS_DIR))

from agentic_reranker.config import RerankerConfig
from agentic_reranker.agent import RerankingAgent, RerankingInput
from agentic_reranker.run_reranking import (
    mentions_to_reranked_dataframe,
    _parse_synonyms,
    _parse_parents,
    _parse_relationships,
)

PROJECT_ROOT = SCRIPTS_DIR.parent.parent
DEFAULT_INPUT = (
    PROJECT_ROOT
    / "data"
    / "2026-02-16-run-output"
    / "merged_dict_gatortron_krissbert_linked_enriched.csv"
)


def load_sample(input_path: Path, n: int, offset: int = 0) -> tuple[list[dict], dict[str, str]]:
    """Load a sample of mentions from the Stage 2 enriched CSV.

    Parses ALL enrichment columns: FSNs, synonyms, definitions, parents,
    relationships. These are embedded in the prompt so the agent doesn't
    need external SNOMED tools.

    Returns:
        Tuple of (mentions list, notes dict).

    Raises:
        FileNotFoundError: If input_path doesn't exist.
        ValueError: If required columns are missing from the CSV.
    """
    if not input_path.exists():
        raise FileNotFoundError(
            f"Input CSV not found: {input_path}\n"
            f"Expected the Stage 2 enriched output CSV at this path.\n"
            f"This file should contain columns: note_id, note_text, start, end, "
            f"mention, concept_candidates, candidate_scores, candidate_semantic_tags, "
            f"candidate_fsns, candidate_synonyms, candidate_definitions, "
            f"candidate_parents, candidate_relationships"
        )

    # Read just the rows we need
    df = pd.read_csv(input_path, dtype=str, skiprows=range(1, offset + 1), nrows=n)

    # Validate required columns
    required_cols = [
        "note_id", "note_text", "start", "end", "mention",
        "concept_candidates", "candidate_scores", "candidate_fsns",
    ]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Input CSV is missing required columns: {missing_cols}\n"
            f"Available columns: {list(df.columns)}\n"
            f"The enriched Stage 2 CSV must contain: {required_cols}\n"
            f"Plus recommended: candidate_synonyms, candidate_definitions, "
            f"candidate_parents, candidate_relationships, candidate_semantic_tags"
        )

    # Warn about missing enrichment columns
    enrichment_cols = [
        "candidate_synonyms", "candidate_definitions",
        "candidate_parents", "candidate_relationships", "candidate_semantic_tags",
    ]
    missing_enrichment = [c for c in enrichment_cols if c not in df.columns]
    if missing_enrichment:
        print(
            f"WARNING: CSV is missing enrichment columns: {missing_enrichment}\n"
            f"The agent will work but may produce less accurate reranking.\n"
            f"For best results, use the fully enriched Stage 2 output.",
            file=sys.stderr,
        )

    df["start"] = pd.to_numeric(df["start"], errors="coerce").fillna(0).astype(int)
    df["end"] = pd.to_numeric(df["end"], errors="coerce").fillna(0).astype(int)

    # Extract notes from the note_text column
    notes: dict[str, str] = {}
    for _, row in df.iterrows():
        nid = str(row["note_id"])
        if nid not in notes:
            notes[nid] = str(row["note_text"])

    # Build mentions list with full enrichment
    mentions = []
    for _, row in df.iterrows():
        candidates = []
        cand_ids = str(row.get("concept_candidates", "")).split("|")
        cand_scores = str(row.get("candidate_scores", "")).split("|")
        cand_tags = str(row.get("candidate_semantic_tags", "")).split("|") if "candidate_semantic_tags" in df.columns else []
        cand_fsns = str(row.get("candidate_fsns", "")).split("|")
        cand_synonyms = str(row.get("candidate_synonyms", "")).split("|") if "candidate_synonyms" in df.columns else []
        cand_definitions = str(row.get("candidate_definitions", "")).split("|") if "candidate_definitions" in df.columns else []
        cand_parents = str(row.get("candidate_parents", "")).split("|") if "candidate_parents" in df.columns else []
        cand_relationships = str(row.get("candidate_relationships", "")).split("|") if "candidate_relationships" in df.columns else []

        for i, cid in enumerate(cand_ids):
            cid = cid.strip()
            if not cid:
                continue

            score = float(cand_scores[i]) if i < len(cand_scores) else 0.0
            tag = cand_tags[i].strip() if i < len(cand_tags) else ""
            fsn = cand_fsns[i].strip() if i < len(cand_fsns) else None

            # Parse enrichment data
            synonyms = _parse_synonyms(cand_synonyms[i]) if i < len(cand_synonyms) else []
            definition = cand_definitions[i].strip() if i < len(cand_definitions) else ""
            parents = _parse_parents(cand_parents[i]) if i < len(cand_parents) else []
            relationships = _parse_relationships(cand_relationships[i]) if i < len(cand_relationships) else []

            candidates.append({
                "concept_id": cid,
                "score": score,
                "term": fsn,
                "fsn": fsn if fsn and fsn != "nan" else None,
                "semantic_tag": tag if tag != "nan" else "",
                "synonyms": synonyms,
                "definition": definition if definition != "nan" else "",
                "parents": parents,
                "relationships": relationships,
            })

        candidates.sort(key=lambda x: x["score"], reverse=True)

        mentions.append({
            "note_id": str(row["note_id"]),
            "start": int(row["start"]),
            "end": int(row["end"]),
            "mention": str(row["mention"]),
            "entity_type": str(row.get("section", "")) if "section" in df.columns else "",
            "candidates": candidates,
            "top_score": candidates[0]["score"] if candidates else 0,
        })

    return mentions, notes


async def run_e2e(
    n: int = 5,
    backend: str = "anthropic",
    model: str | None = None,
    concurrency: int = 3,
    offset: int = 0,
    top_k: int = 5,
    max_tokens: int = 4096,
    thinking_budget: int = 0,
) -> dict:
    """Run e2e test and return timing info."""
    print("=" * 70)
    print(f"AGENTIC RERANKER E2E TEST - {n} mentions (tool-free, enriched prompt)")
    print(f"Backend: {backend}, Model: {model or 'env/default'}")
    print(f"Concurrency: {concurrency}, Top-K: {top_k}")
    print(f"Max tokens: {max_tokens}, Thinking budget: {thinking_budget or 'disabled'}")
    print("=" * 70)

    print(f"\nLoading {n} mentions from offset {offset}...")
    mentions, notes = load_sample(DEFAULT_INPUT, n=n, offset=offset)
    print(f"  Loaded {len(mentions)} mentions from {len(notes)} notes")

    # Show enrichment stats
    has_synonyms = sum(1 for m in mentions for c in m["candidates"][:top_k] if c.get("synonyms"))
    has_parents = sum(1 for m in mentions for c in m["candidates"][:top_k] if c.get("parents"))
    has_defs = sum(1 for m in mentions for c in m["candidates"][:top_k] if c.get("definition"))
    total_cands = sum(min(top_k, len(m["candidates"])) for m in mentions)
    print(f"  Enrichment coverage (top-{top_k} per mention):")
    print(f"    Synonyms: {has_synonyms}/{total_cands}")
    print(f"    Parents:  {has_parents}/{total_cands}")
    print(f"    Definitions: {has_defs}/{total_cands}")

    config = RerankerConfig(
        model=model,
        backend=backend,
        top_k=top_k,
        concurrency=concurrency,
        max_tokens=max_tokens,
        thinking_budget=thinking_budget,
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

    # Run reranking with timing
    print(f"\nRunning reranking on {len(inputs)} mentions...")
    start_time = time.time()

    results = await agent.rerank_batch(
        inputs,
        concurrency=concurrency,
        progress_callback=lambda c, t: print(f"  Progress: {c}/{t}", end="\r"),
    )

    elapsed = time.time() - start_time
    per_mention = elapsed / len(results) if results else 0

    # Print detailed results
    print(f"\n\n{'=' * 70}")
    print("RESULTS")
    print("=" * 70)

    changed_count = 0
    for i, (m, result) in enumerate(zip(mentions, results)):
        print(f"\n--- Mention {i + 1}: \"{m['mention']}\" ---")
        print(f"  Note: {m['note_id']}, pos: {m['start']}-{m['end']}")
        print(f"  Section: {m.get('entity_type', 'Unknown')}")

        # Show original top candidates
        print(f"  Original top-3 candidates:")
        for j, c in enumerate(m["candidates"][:3]):
            print(f"    {j+1}. [{c['concept_id']}] {c.get('fsn', c.get('term', '?'))} "
                  f"(score={c['score']:.4f}, tag={c.get('semantic_tag', '?')})")

        # Show reranked result
        print(f"  Reranked top-3: {result.ranked_concept_ids[:3]}")
        print(f"  Changed top-1: {result.changed}")
        if result.changed:
            changed_count += 1
            print(f"    {result.original_top1} -> {result.reranked_top1}")
        print(f"  Confidence: {result.confidence}")
        reasoning_display = result.reasoning or ""
        if len(reasoning_display) > 200:
            reasoning_display = reasoning_display[:200] + "..."
        print(f"  Reasoning: {reasoning_display}")
        print(f"  Turns: {result.turns_used}, Tools: {result.tools_called}")

        # Merge result into mention for DataFrame output
        mentions[i]["reranking"] = {
            "ranked_concept_ids": result.ranked_concept_ids,
            "confidence": result.confidence,
            "reasoning": result.reasoning,
            "turns_used": result.turns_used,
            "tools_called": result.tools_called,
            "original_top1": result.original_top1,
            "reranked_top1": result.reranked_top1,
            "changed": result.changed,
        }

    # Summary
    print(f"\n{'=' * 70}")
    print("TIMING & SUMMARY")
    print("=" * 70)
    print(f"  Mentions processed: {len(results)}")
    print(f"  Top-1 changed: {changed_count}/{len(results)}")
    print(f"  Total time: {elapsed:.1f}s")
    print(f"  Per mention: {per_mention:.1f}s")
    print(f"  Concurrency: {concurrency}")
    print(f"  Expected turns per mention: 1 (tool-free enriched design)")

    # Save output CSV
    output_df = mentions_to_reranked_dataframe(mentions)
    output_path = PROJECT_ROOT / "research" / "results" / "reranked" / f"e2e_test_{n}_mentions.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(output_path, index=False)
    print(f"\n  Output saved: {output_path}")

    # Confidence distribution
    conf_counts = output_df["rerank_confidence"].value_counts()
    print(f"\n  Confidence distribution:")
    for conf, count in conf_counts.items():
        print(f"    {conf}: {count}")

    return {
        "n": len(results),
        "changed": changed_count,
        "elapsed_s": elapsed,
        "per_mention_s": per_mention,
        "concurrency": concurrency,
    }


def main():
    parser = argparse.ArgumentParser(description="E2E test of agentic reranker")
    parser.add_argument("--n", type=int, default=5, help="Number of mentions to rerank")
    parser.add_argument("--backend", default="claude_code_sdk",
        help="LLM backend: claude_code_sdk (default, uses local subscription), anthropic, ollama, nvidia, openai, gemini")
    parser.add_argument("--model", default=None,
        help="Model name (default: ANTHROPIC_MODEL env var, then claude-sonnet-4-20250514)")
    parser.add_argument("--concurrency", type=int, default=3, help="Parallel API calls")
    parser.add_argument("--offset", type=int, default=0, help="Row offset in CSV")
    parser.add_argument("--top-k", type=int, default=5, help="Top-K candidates")
    parser.add_argument("--max-tokens", type=int, default=4096, help="Max output tokens (default: 4096)")
    parser.add_argument("--thinking-budget", type=int, default=0,
        help="Extended thinking budget in tokens. 0=disabled (default: 0)")
    args = parser.parse_args()

    asyncio.run(run_e2e(
        n=args.n,
        backend=args.backend,
        model=args.model,
        concurrency=args.concurrency,
        offset=args.offset,
        top_k=args.top_k,
        max_tokens=args.max_tokens,
        thinking_budget=args.thinking_budget,
    ))


if __name__ == "__main__":
    main()
