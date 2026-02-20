#!/usr/bin/env python3
"""
Agentic Reranker: CLI entry point for LLM-based candidate reranking.

Takes Stage 2 enriched output CSV with top-k candidates (including FSNs,
synonyms, definitions, parents, relationships) and produces a reranked
ordering using LLM reasoning informed by annotation guidelines.

IMPORTANT: The input CSV must be the ENRICHED Stage 2 output with columns:
  - note_id, note_text, start, end, mention
  - concept_candidates, candidate_scores, candidate_semantic_tags
  - candidate_fsns (REQUIRED)
  - candidate_synonyms, candidate_definitions, candidate_parents,
    candidate_relationships (recommended for best results)

No external SNOMED tools are needed - all data comes from the CSV.

Usage:
    # Batch mode - rerank all mentions
    python run_reranking.py --input enriched_stage2_output.csv --backend claude_code_sdk

    # Small test run
    python run_reranking.py --input enriched_stage2_output.csv \\
        --max-rerankings 10 --backend anthropic

    # Resume from specific row
    python run_reranking.py --input enriched_stage2_output.csv \\
        --start-row 500 --batch-size 100

    # Use instruction-tuned policies
    python run_reranking.py --input enriched_stage2_output.csv \\
        --policies research/results/reranked/tuning_policies.json
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path
from typing import Optional

import pandas as pd
from tqdm import tqdm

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

# ============================================================================
# ENRICHMENT PARSING HELPERS
# ============================================================================


def _parse_synonyms(raw: str) -> list[str]:
    """Parse ';;' delimited synonyms for a single candidate."""
    if not raw or raw == "nan" or (hasattr(raw, '__class__') and raw.__class__.__name__ == 'float'):
        return []
    raw = str(raw)
    if raw == "nan":
        return []
    return [s.strip() for s in raw.split(";;") if s.strip()]


def _parse_parents(raw: str) -> list[dict]:
    """Parse ';;' delimited parents, each formatted as 'concept_id:term'."""
    if not raw or raw == "nan" or (hasattr(raw, '__class__') and raw.__class__.__name__ == 'float'):
        return []
    raw = str(raw)
    if raw == "nan":
        return []
    parents = []
    for p in raw.split(";;"):
        p = p.strip()
        if not p:
            continue
        if ":" in p:
            cid, _, term = p.partition(":")
            parents.append({"concept_id": cid.strip(), "term": term.strip()})
        else:
            parents.append({"concept_id": "", "term": p})
    return parents


def _parse_relationships(raw: str) -> list[str]:
    """Parse ';;' delimited defining relationships."""
    if not raw or raw == "nan" or (hasattr(raw, '__class__') and raw.__class__.__name__ == 'float'):
        return []
    raw = str(raw)
    if raw == "nan":
        return []
    return [r.strip() for r in raw.split(";;") if r.strip()]


# ============================================================================
# CONFIGURATION
# ============================================================================

PROJECT_ROOT = SCRIPTS_DIR.parent.parent
DEFAULT_INPUT = (
    PROJECT_ROOT / "data" / "2026-02-16-run-output"
    / "merged_dict_gatortron_krissbert_linked_enriched.csv"
)
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "research" / "results" / "reranked" / "reranked_predictions.csv"
)


# ============================================================================
# DATA LOADING
# ============================================================================


def load_enriched_mentions(
    input_path: Path,
    start_row: int = 0,
    batch_size: Optional[int] = None,
) -> tuple[list[dict], dict[str, str], int]:
    """Load mentions with enrichment data from the Stage 2 enriched CSV.

    Args:
        input_path: Path to the enriched Stage 2 CSV.
        start_row: Row offset (0-based, skips first N data rows).
        batch_size: Number of rows to read. None = all remaining.

    Returns:
        Tuple of (mentions list, notes dict, total_rows_in_csv).

    Raises:
        FileNotFoundError: If input_path doesn't exist.
        ValueError: If required columns are missing.
    """
    if not input_path.exists():
        raise FileNotFoundError(
            f"\n{'='*60}\n"
            f"INPUT FILE NOT FOUND: {input_path}\n"
            f"{'='*60}\n\n"
            f"The agentic reranker needs the ENRICHED Stage 2 output CSV.\n"
            f"This file must contain pre-computed candidate enrichment data:\n\n"
            f"  Required columns:\n"
            f"    - note_id, note_text, start, end, mention\n"
            f"    - concept_candidates (pipe-delimited concept IDs)\n"
            f"    - candidate_scores (pipe-delimited scores)\n"
            f"    - candidate_fsns (pipe-delimited Fully Specified Names)\n\n"
            f"  Recommended columns (for best reranking accuracy):\n"
            f"    - candidate_semantic_tags\n"
            f"    - candidate_synonyms (;;-delimited within each candidate)\n"
            f"    - candidate_definitions\n"
            f"    - candidate_parents (;;-delimited, format: concept_id:term)\n"
            f"    - candidate_relationships (;;-delimited)\n\n"
            f"Generate this file by running the Stage 2 enrichment pipeline first."
        )

    # Count total rows for progress reporting
    # Use a fast method: count newlines
    with open(input_path, "rb") as f:
        total_rows = sum(1 for _ in f) - 1  # subtract header

    # Read the requested slice
    skiprows = range(1, start_row + 1) if start_row > 0 else None
    df = pd.read_csv(
        input_path, dtype=str,
        skiprows=skiprows,
        nrows=batch_size,
    )

    # Validate required columns
    required_cols = [
        "note_id", "note_text", "start", "end", "mention",
        "concept_candidates", "candidate_scores", "candidate_fsns",
    ]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"\n{'='*60}\n"
            f"MISSING REQUIRED COLUMNS IN CSV\n"
            f"{'='*60}\n\n"
            f"The input CSV at {input_path}\n"
            f"is missing these required columns: {missing_cols}\n\n"
            f"Available columns: {list(df.columns)}\n\n"
            f"The enriched Stage 2 CSV must contain at minimum:\n"
            f"  {required_cols}\n\n"
            f"If your CSV has candidate data but different column names,\n"
            f"please rename them to match the expected format."
        )

    # Check for enrichment columns and warn if missing
    enrichment_cols = {
        "candidate_synonyms": "synonym matching (strong signal for exact matches)",
        "candidate_definitions": "disambiguation between similar concepts",
        "candidate_parents": "SNOMED hierarchy context",
        "candidate_relationships": "defining relationships for disambiguation",
        "candidate_semantic_tags": "entity category matching",
    }
    missing_enrichment = {
        col: desc for col, desc in enrichment_cols.items()
        if col not in df.columns
    }
    if missing_enrichment:
        print(
            f"\nWARNING: CSV is missing enrichment columns. "
            f"Reranking will work but may be less accurate.",
            file=sys.stderr,
        )
        for col, desc in missing_enrichment.items():
            print(f"  - {col}: used for {desc}", file=sys.stderr)
        print(file=sys.stderr)

    df["start"] = pd.to_numeric(df["start"], errors="coerce").fillna(0).astype(int)
    df["end"] = pd.to_numeric(df["end"], errors="coerce").fillna(0).astype(int)

    # Extract notes
    notes: dict[str, str] = {}
    for _, row in df.iterrows():
        nid = str(row["note_id"])
        if nid not in notes:
            notes[nid] = str(row["note_text"])

    # Build mentions with full enrichment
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

    return mentions, notes, total_rows


# ============================================================================
# OUTPUT FORMATTING
# ============================================================================


def mentions_to_reranked_dataframe(
    mentions: list[dict],
    allow_drop_action: bool = True,
    max_original_score_for_top1_change: Optional[float] = None,
    max_top1_gap_for_change: Optional[float] = None,
    min_confidence_for_top1_change: Optional[str] = None,
    apply_non_top1_reorders: bool = True,
) -> pd.DataFrame:
    """Convert reranked mentions to a DataFrame compatible with eval_topk.py.

    Output columns include both eval_topk-compatible columns and diagnostic columns.

    Handles three actions:
    - rerank: standard reordering (concept_id = reranked top-1)
    - drop: concept_id = "", action = "drop"
    - modify_span: updated start/end/mention, original preserved

    Optional post-rerank guardrails (for precision):
    - if allow_drop_action is False, drop actions are reverted to original prediction
    - if max_original_score_for_top1_change is set, changed top-1 predictions are
      reverted when original top score is above this threshold
    - if max_top1_gap_for_change is set, changed top-1 predictions are reverted
      when (original top-1 score - original top-2 score) is above this threshold
    - if min_confidence_for_top1_change is set, changed top-1 predictions are
      reverted unless confidence >= required level (low < medium < high)
    - if apply_non_top1_reorders is False, candidate list reorders that do not
      change top-1 are reverted to original ordering
    """
    rows = []
    conf_level = {"low": 0, "medium": 1, "high": 2}
    min_conf_required = (
        str(min_confidence_for_top1_change).strip().lower()
        if min_confidence_for_top1_change is not None
        else None
    )

    for m in mentions:
        reranking_raw = m.get("reranking", {})
        reranking = reranking_raw if isinstance(reranking_raw, dict) else {}
        candidates = m.get("candidates", [])
        original_top1 = candidates[0].get("concept_id") if candidates else None
        original_cand_ids = [c.get("concept_id", "") for c in candidates]
        original_top1_score = float(candidates[0].get("score", 0) or 0) if candidates else 0.0
        original_top2_score = (
            float(candidates[1].get("score", 0) or 0) if len(candidates) > 1 else None
        )
        original_top1_gap = (
            original_top1_score - original_top2_score
            if original_top2_score is not None
            else None
        )

        action = reranking.get("action", "rerank")
        raw_action = action
        was_reranked = bool(reranking)
        top_score = float(m.get("top_score", 0) or 0)
        guardrail_applied = False
        guardrail_reason = ""
        ranked_ids = list(reranking.get("ranked_concept_ids", original_cand_ids))
        if not ranked_ids:
            ranked_ids = original_cand_ids
        proposed_top1 = (
            "" if action == "drop"
            else (ranked_ids[0] if ranked_ids else original_top1)
        )
        changed_top1 = proposed_top1 != (original_top1 or "")

        if action == "drop" and not allow_drop_action:
            guardrail_applied = True
            guardrail_reason = "drop_blocked"
            action = "rerank"
            reranking = {
                **reranking,
                "ranked_concept_ids": original_cand_ids,
                "action": "rerank",
            }
            ranked_ids = original_cand_ids
            proposed_top1 = original_top1
            changed_top1 = False

        if (
            changed_top1
            and max_original_score_for_top1_change is not None
            and top_score > max_original_score_for_top1_change
        ):
            guardrail_applied = True
            guardrail_reason = (
                f"score_gate:{top_score:.6f}>{max_original_score_for_top1_change:.6f}"
            )
            action = "rerank"
            reranking = {
                **reranking,
                "ranked_concept_ids": original_cand_ids,
                "action": "rerank",
                "modified_span": None,
            }
            ranked_ids = original_cand_ids
            proposed_top1 = original_top1
            changed_top1 = False

        if (
            changed_top1
            and max_top1_gap_for_change is not None
            and original_top1_gap is not None
            and original_top1_gap > max_top1_gap_for_change
        ):
            guardrail_applied = True
            guardrail_reason = (
                f"gap_gate:{original_top1_gap:.6f}>{max_top1_gap_for_change:.6f}"
            )
            action = "rerank"
            reranking = {
                **reranking,
                "ranked_concept_ids": original_cand_ids,
                "action": "rerank",
                "modified_span": None,
            }
            ranked_ids = original_cand_ids
            proposed_top1 = original_top1
            changed_top1 = False

        conf = str(reranking.get("confidence", "") or "").strip().lower()
        if changed_top1 and min_conf_required in conf_level:
            if conf_level.get(conf, -1) < conf_level[min_conf_required]:
                guardrail_applied = True
                guardrail_reason = f"confidence_gate:{conf}<{min_conf_required}"
                action = "rerank"
                reranking = {
                    **reranking,
                    "ranked_concept_ids": original_cand_ids,
                    "action": "rerank",
                    "modified_span": None,
                }
                ranked_ids = original_cand_ids
                proposed_top1 = original_top1
                changed_top1 = False

        if (not changed_top1) and (not apply_non_top1_reorders):
            if ranked_ids and ranked_ids != original_cand_ids:
                guardrail_applied = True
                guardrail_reason = "non_top1_reorder_blocked"
                reranking = {
                    **reranking,
                    "ranked_concept_ids": original_cand_ids,
                    "action": "rerank",
                }
                ranked_ids = original_cand_ids

        modified_span_raw = reranking.get("modified_span", {})
        modified_span = modified_span_raw if isinstance(modified_span_raw, dict) else {}
        has_valid_modified_span = bool(
            modified_span
            and modified_span.get("new_start") is not None
            and modified_span.get("new_end") is not None
            and modified_span.get("new_mention_text") is not None
        )
        if action == "modify_span" and not has_valid_modified_span:
            guardrail_applied = True
            guardrail_reason = "invalid_modify_span_payload"
            action = "rerank"
            reranking = {
                **reranking,
                "ranked_concept_ids": ranked_ids,
                "action": "rerank",
                "modified_span": None,
            }
            modified_span = {}
            has_valid_modified_span = False

        changed_any = changed_top1
        if action == "modify_span" and has_valid_modified_span:
            try:
                new_start_i = int(modified_span.get("new_start"))
                new_end_i = int(modified_span.get("new_end"))
            except (TypeError, ValueError):
                new_start_i = int(m["start"])
                new_end_i = int(m["end"])
            changed_any = (
                changed_top1
                or new_start_i != int(m["start"])
                or new_end_i != int(m["end"])
                or str(modified_span.get("new_mention_text", m["mention"])) != str(m["mention"])
            )

        if action == "drop":
            row = {
                "note_id": m["note_id"],
                "start": m["start"],
                "end": m["end"],
                "mention": m["mention"],
                "concept_id": "",
                "concept_candidates": "",
                "score": m.get("top_score", 0),
                "original_concept_id": original_top1,
                "original_concept_candidates": "|".join(original_cand_ids),
                "original_top1_score": original_top1_score,
                "original_top2_score": original_top2_score,
                "original_top1_gap": original_top1_gap,
                "was_reranked": was_reranked,
                "rerank_changed_top1": changed_top1,
                "rerank_changed_any": changed_any,
                "rerank_confidence": reranking.get("confidence"),
                "rerank_reasoning": reranking.get("reasoning"),
                "rerank_input_tokens": reranking.get("input_tokens", 0),
                "rerank_output_tokens": reranking.get("output_tokens", 0),
                "rerank_estimated_cost_usd": reranking.get("estimated_cost_usd", 0.0),
                "rerank_turns_used": reranking.get("turns_used", 0),
                "rerank_tools_called": ",".join(reranking.get("tools_called", [])),
                "action": "drop",
                "raw_action": raw_action,
                "drop_reason": reranking.get("drop_reason", ""),
                "guardrail_applied": guardrail_applied,
                "guardrail_reason": guardrail_reason,
            }
        elif action == "modify_span":
            reranked_top1 = ranked_ids[0] if ranked_ids else original_top1
            try:
                span_start = int(modified_span.get("new_start", m["start"]))
                span_end = int(modified_span.get("new_end", m["end"]))
            except (TypeError, ValueError):
                span_start = int(m["start"])
                span_end = int(m["end"])

            row = {
                "note_id": m["note_id"],
                "start": span_start,
                "end": span_end,
                "mention": modified_span.get("new_mention_text", m["mention"]),
                "concept_id": reranked_top1,
                "concept_candidates": "|".join(ranked_ids),
                "score": m.get("top_score", 0),
                "original_concept_id": original_top1,
                "original_concept_candidates": "|".join(original_cand_ids),
                "original_top1_score": original_top1_score,
                "original_top2_score": original_top2_score,
                "original_top1_gap": original_top1_gap,
                "original_start": m["start"],
                "original_end": m["end"],
                "original_mention": m["mention"],
                "was_reranked": was_reranked,
                "rerank_changed_top1": changed_top1,
                "rerank_changed_any": changed_any,
                "rerank_confidence": reranking.get("confidence"),
                "rerank_reasoning": reranking.get("reasoning"),
                "rerank_input_tokens": reranking.get("input_tokens", 0),
                "rerank_output_tokens": reranking.get("output_tokens", 0),
                "rerank_estimated_cost_usd": reranking.get("estimated_cost_usd", 0.0),
                "rerank_turns_used": reranking.get("turns_used", 0),
                "rerank_tools_called": ",".join(reranking.get("tools_called", [])),
                "action": "modify_span",
                "raw_action": raw_action,
                "guardrail_applied": guardrail_applied,
                "guardrail_reason": guardrail_reason,
            }
        else:
            # Default: rerank
            reranked_top1 = ranked_ids[0] if ranked_ids else original_top1

            row = {
                "note_id": m["note_id"],
                "start": m["start"],
                "end": m["end"],
                "mention": m["mention"],
                "concept_id": reranked_top1,
                "concept_candidates": "|".join(ranked_ids),
                "score": m.get("top_score", 0),
                "original_concept_id": original_top1,
                "original_concept_candidates": "|".join(original_cand_ids),
                "original_top1_score": original_top1_score,
                "original_top2_score": original_top2_score,
                "original_top1_gap": original_top1_gap,
                "was_reranked": was_reranked,
                "rerank_changed_top1": changed_top1,
                "rerank_changed_any": changed_any,
                "rerank_confidence": reranking.get("confidence"),
                "rerank_reasoning": reranking.get("reasoning"),
                "rerank_input_tokens": reranking.get("input_tokens", 0),
                "rerank_output_tokens": reranking.get("output_tokens", 0),
                "rerank_estimated_cost_usd": reranking.get("estimated_cost_usd", 0.0),
                "rerank_turns_used": reranking.get("turns_used", 0),
                "rerank_tools_called": ",".join(reranking.get("tools_called", [])),
                "action": "rerank",
                "raw_action": raw_action,
                "guardrail_applied": guardrail_applied,
                "guardrail_reason": guardrail_reason,
            }

        rows.append(row)

    return pd.DataFrame(rows)


# ============================================================================
# MAIN RERANKING LOGIC
# ============================================================================


async def rerank_mentions(
    mentions: list[dict],
    notes: dict[str, str],
    config: RerankerConfig,
    max_rerankings: Optional[int] = None,
    checkpoint_path: Optional[Path] = None,
    allow_drop_action: bool = True,
    max_original_score_for_top1_change: Optional[float] = None,
    max_top1_gap_for_change: Optional[float] = None,
    min_confidence_for_top1_change: Optional[str] = None,
    apply_non_top1_reorders: bool = True,
) -> list[dict]:
    """Rerank mentions using the LLM agent.

    The agent always reranks. No score thresholds gate its behavior.
    Filtering (which mentions to send) is done by the caller.
    """
    agent = RerankingAgent(config=config)

    to_rerank = mentions
    if max_rerankings:
        to_rerank = mentions[:max_rerankings]

    print(f"\nMentions to rerank: {len(to_rerank)} / {len(mentions)}")
    print(f"Backend: {config.backend}")
    print(f"Model: {agent.model}")
    print(f"Max tokens: {config.max_tokens}")
    print(f"Thinking budget: {config.thinking_budget or 'disabled'}")
    print(f"Top-K: {config.top_k}")
    print(f"Context window (chars/side): {config.context_window_chars}")
    print(f"System prompt cap (chars): {config.system_prompt_max_chars}")
    print(f"Concurrency: {config.concurrency}")

    if not to_rerank:
        print("No mentions to rerank.")
        return mentions

    # Prepare inputs (no external enrichment needed - data comes from CSV)
    inputs: list[RerankingInput] = []
    input_indices: list[int] = []

    for i, m in enumerate(mentions):
        if m not in to_rerank:
            continue

        note_text = notes.get(m["note_id"], "")
        if not note_text:
            print(
                f"WARNING: No note text found for note_id={m['note_id']}. "
                f"Skipping mention '{m['mention']}' at pos {m['start']}-{m['end']}. "
                f"Note text is required for clinical context.",
                file=sys.stderr,
            )
            continue

        if not m["candidates"]:
            print(
                f"WARNING: No candidates for mention '{m['mention']}' "
                f"(note_id={m['note_id']}, pos={m['start']}-{m['end']}). Skipping.",
                file=sys.stderr,
            )
            continue

        inputs.append(
            RerankingInput(
                mention=m["mention"],
                candidates=m["candidates"],
                note_id=m["note_id"],
                note_text=note_text,
                start=m["start"],
                end=m["end"],
                entity_type=m.get("entity_type"),
                top_k=config.top_k,
            )
        )
        input_indices.append(i)

    if not inputs:
        print(
            "ERROR: No valid mentions to rerank after filtering. "
            "Check that note_text and candidates are present in the input CSV.",
            file=sys.stderr,
        )
        return mentions

    # Progress tracking
    pbar = tqdm(total=len(inputs), desc="Reranking")

    def progress_callback(completed: int, total: int) -> None:
        pbar.n = completed
        pbar.refresh()

    # Process in chunks for auto-saving
    chunk_size = config.autosave_interval
    for chunk_start in range(0, len(inputs), chunk_size):
        chunk_end = min(chunk_start + chunk_size, len(inputs))
        chunk_inputs = inputs[chunk_start:chunk_end]
        chunk_indices = input_indices[chunk_start:chunk_end]

        chunk_results = await agent.rerank_batch(
            chunk_inputs,
            concurrency=config.concurrency,
            progress_callback=lambda c, t: progress_callback(chunk_start + c, len(inputs)),
        )

        # Merge results
        for idx, result in zip(chunk_indices, chunk_results):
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
            }

        # Auto-save checkpoint
        if checkpoint_path:
            checkpoint_df = mentions_to_reranked_dataframe(
                mentions,
                allow_drop_action=allow_drop_action,
                max_original_score_for_top1_change=max_original_score_for_top1_change,
                max_top1_gap_for_change=max_top1_gap_for_change,
                min_confidence_for_top1_change=min_confidence_for_top1_change,
                apply_non_top1_reorders=apply_non_top1_reorders,
            )
            checkpoint_df.to_csv(checkpoint_path, index=False)
            print(
                f"\n  Checkpoint saved: {chunk_end}/{len(inputs)} reranked -> {checkpoint_path}"
            )

    pbar.close()
    return mentions


# ============================================================================
# CLI MAIN
# ============================================================================


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Agentic Reranker: LLM-based candidate reranking for SNOMED CT entity linking"
    )

    # Input/Output
    parser.add_argument(
        "--input", "-i", type=Path, default=None,
        help=f"Enriched Stage 2 output CSV (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--output", "-o", type=Path, default=None,
        help=f"Output CSV path (default: {DEFAULT_OUTPUT})",
    )

    # Agent settings
    parser.add_argument(
        "--backend", "-b", type=str, default="claude_code_sdk",
        choices=["claude_code_sdk", "anthropic", "ollama", "nvidia", "openai", "gemini"],
        help="LLM backend (default: claude_code_sdk - uses local Claude Code subscription)",
    )
    parser.add_argument(
        "--model", "-m", type=str, default=None,
        help="Model name override (otherwise backend-specific default is used)",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Candidates per mention (default: 5)")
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
    parser.add_argument("--concurrency", type=int, default=5, help="Parallel API calls (default: 5)")
    parser.add_argument("--max-tokens", type=int, default=4096, help="Max output tokens (default: 4096)")
    parser.add_argument("--thinking-budget", type=int, default=0,
        help="Extended thinking budget in tokens. 0=disabled (default: 0)")
    parser.add_argument("--max-rerankings", type=int, default=None, help="Cap for cost control")
    parser.add_argument(
        "--prompts-dir", type=Path, default=None,
        help="Override prompt templates directory",
    )
    parser.add_argument(
        "--policies", type=Path, default=None,
        help="Path to learned policies JSON from instruction tuning",
    )

    # Batching
    parser.add_argument("--batch-size", type=int, default=None, help="Rows to process per batch")
    parser.add_argument("--start-row", type=int, default=0, help="Start from this row (0-based)")
    parser.add_argument(
        "--autosave-interval", type=int, default=100,
        help="Save checkpoint every N rerankings (default: 100). 0 to disable.",
    )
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

    args = parser.parse_args()

    # Check API keys with clear messages
    if args.backend == "anthropic" and not os.environ.get("ANTHROPIC_API_KEY"):
        print(
            "\nERROR: ANTHROPIC_API_KEY environment variable not set.\n\n"
            "Set it in your shell:\n"
            "  export ANTHROPIC_API_KEY=sk-ant-...\n\n"
            "Or create a .env.local file in the project root:\n"
            "  ANTHROPIC_API_KEY=sk-ant-...\n",
            file=sys.stderr,
        )
        sys.exit(1)
    if args.backend == "nvidia" and not os.environ.get("NVIDIA_API_KEY"):
        print("ERROR: NVIDIA_API_KEY environment variable not set", file=sys.stderr)
        sys.exit(1)
    if args.backend == "openai" and not os.environ.get("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY environment variable not set", file=sys.stderr)
        sys.exit(1)
    if args.backend == "gemini" and not os.environ.get("GEMINI_API_KEY"):
        print("ERROR: GEMINI_API_KEY environment variable not set", file=sys.stderr)
        sys.exit(1)

    # Build config
    config = RerankerConfig(
        model=args.model,
        backend=args.backend,
        top_k=args.top_k,
        context_window_chars=args.context_window_chars,
        system_prompt_max_chars=args.system_prompt_max_chars,
        concurrency=args.concurrency,
        max_tokens=args.max_tokens,
        thinking_budget=args.thinking_budget,
        prompts_dir=args.prompts_dir,
        policies_path=args.policies,
        autosave_interval=args.autosave_interval if args.autosave_interval > 0 else 100,
        enable_cache=True,
    )

    # Batch mode
    input_path = args.input or DEFAULT_INPUT
    output_path = args.output or DEFAULT_OUTPUT

    print("\n" + "=" * 60)
    print("AGENTIC RERANKER (tool-free, enriched prompt)")
    print(f"Backend: {args.backend}")
    print("=" * 60)
    print(f"\nInput: {input_path}")
    print(f"Output: {output_path}")
    if args.prompts_dir:
        print(f"Prompt templates: {args.prompts_dir}")
    if args.policies:
        print(f"Policies file: {args.policies}")
    print(
        "Guardrails: "
        f"allow_drop_action={args.allow_drop_action}, "
        "max_original_score_for_top1_change="
        f"{None if args.max_original_score_for_top1_change < 0 else args.max_original_score_for_top1_change}, "
        f"max_top1_gap_for_change={None if args.max_top1_gap_for_change < 0 else args.max_top1_gap_for_change}, "
        f"min_confidence_for_top1_change={args.min_confidence_for_top1_change}, "
        f"apply_non_top1_reorders={args.apply_non_top1_reorders}"
    )

    # Load data
    print("\nLoading enriched Stage 2 output...")
    mentions, notes, total_rows = load_enriched_mentions(
        input_path,
        start_row=args.start_row,
        batch_size=args.batch_size,
    )
    print(f"  Loaded {len(mentions)} mentions from {len(notes)} notes")
    print(f"  Total rows in CSV: {total_rows}")

    if not mentions:
        print("ERROR: No mentions loaded from CSV. Check the file is not empty.", file=sys.stderr)
        sys.exit(1)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Checkpoint path
    checkpoint_path = None
    if args.autosave_interval > 0:
        checkpoint_path = output_path.with_name(
            f"{output_path.stem}_checkpoint{output_path.suffix}"
        )
        print(
            f"\nAuto-save enabled: every {args.autosave_interval} "
            f"rerankings -> {checkpoint_path}"
        )

    # Run reranking
    mentions = asyncio.run(
        rerank_mentions(
            mentions=mentions,
            notes=notes,
            config=config,
            max_rerankings=args.max_rerankings,
            checkpoint_path=checkpoint_path,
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
        )
    )

    # Convert to DataFrame and save
    result_df = mentions_to_reranked_dataframe(
        mentions,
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
    )

    if args.batch_size is not None:
        batch_output_path = output_path.with_name(
            f"{output_path.stem}_batch{args.start_row}-{args.start_row + len(result_df)}{output_path.suffix}"
        )
        print(f"\nSaving batch results to {batch_output_path}")
        result_df.to_csv(batch_output_path, index=False)
        print(f"(Use --start-row {args.start_row + len(result_df)} for next batch)")
    else:
        print(f"\nSaving results to {output_path}")
        result_df.to_csv(output_path, index=False)

    # Summary
    reranked_count = result_df["was_reranked"].sum()
    changed_count = result_df["rerank_changed_top1"].sum()

    print("\n" + "-" * 60)
    print("SUMMARY")
    print("-" * 60)
    if args.batch_size is not None:
        print(
            f"Batch: {args.start_row} - {args.start_row + len(result_df) - 1} "
            f"of {total_rows} total rows"
        )
    print(f"Mentions in this run: {len(result_df)}")
    print(f"Reranked by LLM: {reranked_count}")
    print(f"Top-1 changed: {changed_count}")
    if "guardrail_applied" in result_df.columns:
        print(f"Guardrails applied: {int(result_df['guardrail_applied'].sum())}")

    if reranked_count > 0:
        conf_counts = (
            result_df[result_df["was_reranked"]]["rerank_confidence"].value_counts()
        )
        print("\nConfidence distribution:")
        for conf, count in conf_counts.items():
            print(f"  {conf}: {count}")


if __name__ == "__main__":
    main()
