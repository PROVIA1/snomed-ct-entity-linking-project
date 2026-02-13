#!/usr/bin/env python3
"""
Stage 3: Concept ID Verification

This script runs LLM-based verification on Stage 2 output to improve
SNOMED concept assignment accuracy.

Verification Strategy:
- Uses TOPK=5 mode (presents top 5 candidates to LLM)
- Verifies predictions in the "uncertain zone": 0.96 <= score < 0.99
- Skips below 0.96 (high FP rate, not worth verification)
- Skips above 0.99 (high confidence, LLM unlikely to improve)

Supports four backends:
- Ollama (default): Local models like Qwen 2.5, Llama, etc. No API key needed.
- Anthropic: Claude API. Requires ANTHROPIC_API_KEY.
- NVIDIA: NVIDIA NIM API (Kimi K2.5, etc.). Requires NVIDIA_API_KEY. 
- OpenAI: GPT-4o, GPT-4o-mini, etc. Requires OPENAI_API_KEY.

Usage:
    # Using Ollama (default) - local Qwen 2.5 32B
    python run_verification.py --text "chest pain" --note "Patient has chest pain..."
    python run_verification.py --input stage2_output.csv

    # Using OpenAI GPT-4o-mini
    python run_verification.py --backend openai --input stage2_output.csv

    # Using NVIDIA NIM (Kimi K2.5 - FREE API, 40 RPM)
    python run_verification.py --backend nvidia --input stage2_output.csv

    # Verify all predictions regardless of score
    python run_verification.py --input stage2_output.csv --verify-all

    # Set custom score threshold (verify predictions below this score)
    python run_verification.py --input stage2_output.csv --score-threshold 0.98

    # Use calibrated scores (raw 0.99 ≈ 84% actual accuracy)
    python run_verification.py --input stage2_output.csv --use-calibrated --score-threshold 0.85

    # Use a specific model
    python run_verification.py --backend openai --model gpt-4o --input stage2_output.csv

Prerequisites:
    - Ollama backend: Ollama installed and running (ollama serve)
    - Anthropic backend: ANTHROPIC_API_KEY environment variable set
    - NVIDIA backend: NVIDIA_API_KEY environment variable set (get free key at https://build.nvidia.com)
    - OpenAI backend: OPENAI_API_KEY environment variable set
    - Stage 2 output CSV with columns: note_id, start, end, mention, concept_id, score, fsn, semantic_tag
    - Access to SNOMED RF2 files and Qdrant (for tool execution)

Example text usage
    python  research/scripts/concept_id_verification_agent/run_verification.py \
    --backend ollama \
    --model qwen2.5:32b-instruct-q4_K_M \
    --text "block" \
    --note "Cardiac: Regular rate and rhythm. ECG shows right bundle branch block. No murmurs, rubs, or gallops."

"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Optional

import pandas as pd
from tqdm import tqdm

# Add parent directory to path
SCRIPTS_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(SCRIPTS_DIR))

from concept_id_verification_agent.agent import (
    VerificationAgent,
    VerificationInput,
    VerificationResult,
    VerificationMode,
    verify_single_sync,
    DEFAULT_MODEL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_NVIDIA_MODEL,
)

# ============================================================================
# CONFIGURATION
# ============================================================================

PROJECT_ROOT = SCRIPTS_DIR.parent.parent
DEFAULT_INPUT = PROJECT_ROOT / "research" / "results" / "stage2_output" / "linked_predictions.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "research" / "results" / "stage3_output" / "verified_predictions.csv"

# ============================================================================
# VERIFICATION STRATEGY
# ============================================================================
#
# Simple TOPK=5 verification for predictions in the "uncertain" zone:
#   - score >= 0.96 (min cutoff) AND score < 0.99 (threshold)
#
# Why not BINARY mode?
#   - BINARY (gap-based) only presents top 2 candidates
#   - Analysis shows 44% of triggered errors have gold at rank 3+ (unfixable!)
#   - TOPK=5 reaches 74% of errors vs 49% for BINARY
#
# Skip verification below 0.96:
#   - ~60% FP rate at low scores - not worth LLM verification
#   - Better to filter these out in post-processing
#
# Skip verification above 0.99:
#   - High confidence predictions, 90%+ accuracy
#   - LLM unlikely to improve and may hurt
# ============================================================================

# Score threshold - verify predictions below this (but above min cutoff)
# Raw 0.99 ≈ 84% actual accuracy, raw 0.995 ≈ 94% accuracy
DEFAULT_SCORE_THRESHOLD = 0.99  # Verify predictions with raw score below this

# DEPRECATED: Gap threshold for BINARY mode - removed because:
# - 44% of gap-triggered errors have gold at rank 3+ (unfixable with binary choice)
# - TOPK=5 is strictly better (74% vs 49% error reachability)
# DEFAULT_GAP_THRESHOLD = 0.005  # DEPRECATED - use TOPK=5 instead

# Minimum score cutoff - skip verification below this
# At score < 0.96: ~60% FP rate - not worth LLM verification, filter these out
DEFAULT_MIN_SCORE_CUTOFF = 0.96

# Calibration lookup (raw -> realistic probability)
# Derived from isotonic regression on training data
SCORE_CALIBRATION = {
    0.940: 0.00,
    0.950: 0.28,
    0.960: 0.33,
    0.970: 0.47,
    0.980: 0.66,
    0.985: 0.76,
    0.990: 0.84,
    0.995: 0.94,
    0.999: 0.98,
}

def calibrate_score(raw_score: float) -> float:
    """Convert raw embedding score to calibrated probability."""
    # Linear interpolation between calibration points
    import bisect
    keys = sorted(SCORE_CALIBRATION.keys())
    if raw_score <= keys[0]:
        return SCORE_CALIBRATION[keys[0]]
    if raw_score >= keys[-1]:
        return SCORE_CALIBRATION[keys[-1]]

    idx = bisect.bisect_right(keys, raw_score)
    x0, x1 = keys[idx-1], keys[idx]
    y0, y1 = SCORE_CALIBRATION[x0], SCORE_CALIBRATION[x1]
    # Linear interpolation
    return y0 + (y1 - y0) * (raw_score - x0) / (x1 - x0)


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def load_stage2_output(path: Path) -> pd.DataFrame:
    """Load Stage 2 output CSV."""
    df = pd.read_csv(path, dtype=str)

    # Ensure required columns exist
    required_cols = ["note_id", "start", "end", "mention"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    # Convert numeric columns
    df["start"] = pd.to_numeric(df["start"], errors="coerce").fillna(0).astype(int)
    df["end"] = pd.to_numeric(df["end"], errors="coerce").fillna(0).astype(int)
    if "score" in df.columns:
        df["score"] = pd.to_numeric(df["score"], errors="coerce").fillna(0.0)

    return df


def load_notes(notes_dir: Path = None) -> dict[str, str]:
    """Load clinical notes into a dict."""
    if notes_dir:
        # Load from specified directory
        notes = {}
        for f in notes_dir.glob("*.txt"):
            notes[f.stem] = f.read_text()
        return notes

    # Load from default data paths
    data_dir = PROJECT_ROOT / "research" / "data"
    notes = {}

    # Try common note file locations
    note_files = [
        data_dir / "mimic-iv_notes_test_set.csv",
        data_dir / "mimic-iv_notes_training_set.csv",
    ]

    for note_file in note_files:
        if note_file.exists():
            df = pd.read_csv(note_file, dtype=str)
            id_col = "note_id" if "note_id" in df.columns else df.columns[0]
            text_col = "text" if "text" in df.columns else df.columns[1]
            for _, row in df.iterrows():
                notes[str(row[id_col])] = str(row[text_col])

    return notes


def enrich_candidates_with_fsn(candidates: list[dict], tool_handlers) -> list[dict]:
    """Look up FSN for each candidate that doesn't have one."""
    for c in candidates:
        if c.get("fsn") is None and c.get("concept_id"):
            try:
                details = tool_handlers.get_concept_details(c["concept_id"])
                if "error" not in details:
                    c["fsn"] = details.get("fsn")
                    if not c.get("semantic_tag"):
                        c["semantic_tag"] = details.get("semantic_tag", "")
            except Exception:
                pass  # Keep fsn as None if lookup fails
    return candidates


def group_candidates_by_mention(df: pd.DataFrame) -> list[dict]:
    """
    Group rows by mention (note_id, start, end) and collect candidates.

    Stage 2 output stores top-k candidates as pipe-delimited strings in:
    - concept_candidates: pipe-delimited concept IDs
    - candidate_scores: pipe-delimited scores
    - candidate_semantic_tags: pipe-delimited semantic tags

    Also computes score gap between top-1 and top-2 candidates.
    """
    groups = df.groupby(["note_id", "start", "end", "mention"])

    mentions = []
    for (note_id, start, end, mention), group in groups:
        first_row = group.iloc[0]

        # Parse pipe-delimited candidate columns (preferred)
        candidates = []
        if "concept_candidates" in first_row.index and pd.notna(first_row.get("concept_candidates")):
            try:
                concept_ids = str(first_row["concept_candidates"]).split("|")
                scores_str = str(first_row.get("candidate_scores", "")).split("|")
                sem_tags_str = str(first_row.get("candidate_semantic_tags", "")).split("|")

                for i, cid in enumerate(concept_ids):
                    score = float(scores_str[i]) if i < len(scores_str) else 0.0
                    sem_tag = sem_tags_str[i] if i < len(sem_tags_str) else ""
                    candidates.append({
                        "concept_id": cid.strip(),
                        "score": score,
                        "term": first_row.get("matched_term") if i == 0 else None,
                        "fsn": None,
                        "semantic_tag": sem_tag.strip(),
                    })
            except (ValueError, IndexError) as e:
                pass  # Fall back to single-row extraction

        # Fallback: extract from row columns (for older format)
        if not candidates:
            for _, row in group.iterrows():
                candidates.append({
                    "concept_id": row.get("concept_id"),
                    "score": float(row.get("score", 0)),
                    "term": row.get("term", row.get("matched_term")),
                    "fsn": row.get("fsn"),
                    "semantic_tag": row.get("semantic_tag"),
                })

        # Sort by score descending
        candidates.sort(key=lambda x: x["score"], reverse=True)

        # Compute score gap between top 2 candidates
        gap_1_2 = None
        if len(candidates) >= 2:
            gap_1_2 = candidates[0]["score"] - candidates[1]["score"]

        mentions.append({
            "note_id": str(note_id),
            "start": int(start),
            "end": int(end),
            "mention": str(mention),
            "entity_type": group.iloc[0].get("entity_type"),
            "candidates": candidates,
            "top_score": candidates[0]["score"] if candidates else 0,
            "gap_1_2": gap_1_2,
        })

    return mentions


def should_verify(
    mention: dict,
    score_threshold: float,
    verify_all: bool,
    use_calibrated: bool = False,
    min_score_cutoff: float = None,
    gap_threshold: float = None
) -> tuple[bool, Optional[VerificationMode]]:
    """
    Determine if a mention needs verification.

    Strategy:
    - If gap_threshold is set: use BINARY mode for tight competitions (gap_1_2 <= threshold)
    - Otherwise: use TOPK mode for score-based filtering

    Returns:
        Tuple of (should_verify: bool, mode: VerificationMode or None)
    """
    raw_score = mention["top_score"]
    gap_1_2 = mention.get("gap_1_2")

    # Skip verification below minimum score cutoff
    if min_score_cutoff is not None and raw_score < min_score_cutoff:
        return False, None

    # Gap-based filtering: use BINARY mode for tight competitions
    if gap_threshold is not None:
        if gap_1_2 is not None and gap_1_2 <= gap_threshold:
            # Also check score threshold if set
            if raw_score < score_threshold:
                return True, VerificationMode.BINARY
        return False, None

    if verify_all:
        return True, VerificationMode.TOPK

    # Score-based filtering: use TOPK mode
    if use_calibrated:
        calibrated = calibrate_score(raw_score)
        if calibrated < score_threshold:
            return True, VerificationMode.TOPK
    else:
        if raw_score < score_threshold:
            return True, VerificationMode.TOPK

    return False, None


# ============================================================================
# MAIN VERIFICATION LOGIC
# ============================================================================

async def verify_mentions(
    mentions: list[dict],
    notes: dict[str, str],
    model: str = DEFAULT_MODEL,
    backend: str = "anthropic",
    score_threshold: float = DEFAULT_SCORE_THRESHOLD,
    verify_all: bool = False,
    concurrency: int = 5,
    max_verifications: int = None,
    use_calibrated: bool = False,
    min_score_cutoff: float = None,
    gap_threshold: float = None,
    checkpoint_path: Path = None,
    autosave_interval: int = 100,
) -> list[dict]:
    """
    Verify mentions using the LLM agent.

    Simple verification strategy using TOPK=5:
    - Verify predictions with score >= min_score_cutoff AND score < score_threshold
    - Skip below min_score_cutoff (high FP rate, not worth LLM verification)
    - Skip above score_threshold (high confidence, LLM unlikely to improve)

    Args:
        mentions: List of mention dicts from group_candidates_by_mention
        notes: Dict mapping note_id to note text
        model: Model to use (defaults based on backend)
        backend: "anthropic", "ollama", "nvidia", or "openai"
        score_threshold: Verify predictions below this score (default: 0.99)
        verify_all: If True, verify all predictions regardless of score
        concurrency: Maximum concurrent API calls
        max_verifications: Maximum number of verifications (for testing/cost control)
        use_calibrated: If True, compare calibrated scores against threshold
        min_score_cutoff: Skip verification below this score (default: 0.96)
        gap_threshold: Only verify if gap_1_2 <= this value (tight competition between top 2)
        checkpoint_path: Path to save checkpoints (auto-save results periodically)
        autosave_interval: Save checkpoint every N verifications (default: 100)

    Returns:
        List of mention dicts with verification results added
    """
    agent = VerificationAgent(model=model, backend=backend)

    # Filter mentions that need verification (all use TOPK=5 mode now)
    to_verify = []
    mention_modes = {}  # Map mention index to verification mode
    skipped_low_score = 0
    skipped_high_score = 0

    skipped_large_gap = 0

    for i, m in enumerate(mentions):
        do_verify, mode = should_verify(
            m, score_threshold, verify_all, use_calibrated, min_score_cutoff, gap_threshold
        )
        if do_verify:
            to_verify.append(m)
            mention_modes[i] = mode
        elif min_score_cutoff is not None and m["top_score"] < min_score_cutoff:
            skipped_low_score += 1
        elif gap_threshold is not None and m.get("gap_1_2") is not None and m["gap_1_2"] > gap_threshold:
            skipped_large_gap += 1
        else:
            skipped_high_score += 1

    if max_verifications:
        to_verify = to_verify[:max_verifications]

    print(f"\nMentions to verify: {len(to_verify)} / {len(mentions)}")
    if gap_threshold is not None:
        print(f"  - Mode: BINARY (top 2 only, gap_1_2 <= {gap_threshold})")
    else:
        print(f"  - Mode: TOPK=5 (all verifications)")
    if min_score_cutoff is not None:
        print(f"  - Skipped (score < {min_score_cutoff}): {skipped_low_score}")
    if gap_threshold is not None:
        print(f"  - Skipped (gap_1_2 > {gap_threshold}): {skipped_large_gap}")
    print(f"  - Skipped (score >= {score_threshold}): {skipped_high_score}")
    print(f"Score threshold: {score_threshold} ({'calibrated' if use_calibrated else 'raw'})")
    if min_score_cutoff is not None:
        print(f"Min score cutoff: {min_score_cutoff}")
    print(f"Backend: {backend}")
    print(f"Model: {model or ('default for ' + backend)}")
    print(f"Concurrency: {concurrency}")

    if not to_verify:
        print("No mentions need verification.")
        return mentions

    # Prepare inputs - enrich candidates with FSNs so model sees concept names
    inputs = []
    input_indices = []
    tool_handlers = agent.tool_handlers  # Use agent's tool handlers to look up FSNs

    print("Enriching candidates with FSN names...")
    for i, m in enumerate(mentions):
        if m not in to_verify:
            continue

        note_text = notes.get(m["note_id"], "")
        if not note_text:
            print(f"Warning: No note text found for {m['note_id']}")
            continue

        mode = mention_modes.get(i, VerificationMode.TOPK)
        # Store mode in mention for later retrieval
        m["verification_mode"] = mode.value

        # Enrich candidates with FSN names (only top 2 for binary mode)
        candidates_to_enrich = m["candidates"][:2] if mode == VerificationMode.BINARY else m["candidates"][:5]
        enrich_candidates_with_fsn(candidates_to_enrich, tool_handlers)

        inputs.append(VerificationInput(
            mention=m["mention"],
            candidates=m["candidates"],
            note_id=m["note_id"],
            note_text=note_text,
            start=m["start"],
            end=m["end"],
            entity_type=m.get("entity_type"),
            mode=mode,
        ))
        input_indices.append(i)

    # Progress tracking
    pbar = tqdm(total=len(inputs), desc="Verifying")
    completed_count = 0

    def progress_callback(completed, total):
        pbar.n = completed
        pbar.refresh()

    # Process in chunks for auto-saving
    chunk_size = autosave_interval
    all_results = []

    for chunk_start in range(0, len(inputs), chunk_size):
        chunk_end = min(chunk_start + chunk_size, len(inputs))
        chunk_inputs = inputs[chunk_start:chunk_end]
        chunk_indices = input_indices[chunk_start:chunk_end]

        # Run verification for this chunk
        chunk_results = await agent.verify_batch(
            chunk_inputs,
            concurrency=concurrency,
            progress_callback=lambda c, t: progress_callback(chunk_start + c, len(inputs))
        )

        # Merge chunk results into mentions
        for idx, result in zip(chunk_indices, chunk_results):
            mentions[idx]["verification"] = {
                "status": result.status,
                "verified_concept_id": result.verified_concept_id,
                "verified_fsn": result.verified_fsn,
                "confidence": result.confidence,
                "reasoning": result.reasoning,
                "alternative_concept_id": result.alternative_concept_id,
                "flag_reason": result.flag_reason,
                "turns_used": result.turns_used,
                "tools_called": result.tools_called,
            }

        all_results.extend(chunk_results)
        completed_count = chunk_end

        # Auto-save checkpoint
        if checkpoint_path:
            checkpoint_df = mentions_to_dataframe(mentions)
            checkpoint_df.to_csv(checkpoint_path, index=False)
            print(f"\n  💾 Checkpoint saved: {completed_count}/{len(inputs)} verified -> {checkpoint_path}")

    pbar.close()

    return mentions


def mentions_to_dataframe(mentions: list[dict]) -> pd.DataFrame:
    """Convert verified mentions back to DataFrame format."""
    rows = []

    for m in mentions:
        verification = m.get("verification", {})

        # Use verified concept if available, otherwise use original top candidate
        if verification.get("verified_concept_id"):
            final_concept_id = verification["verified_concept_id"]
            final_fsn = verification.get("verified_fsn")
            was_verified = True
        else:
            top_candidate = m["candidates"][0] if m["candidates"] else {}
            final_concept_id = top_candidate.get("concept_id")
            final_fsn = top_candidate.get("fsn")
            was_verified = False

        row = {
            "note_id": m["note_id"],
            "start": m["start"],
            "end": m["end"],
            "mention": m["mention"],
            "entity_type": m.get("entity_type"),
            "concept_id": final_concept_id,
            "fsn": final_fsn,
            "original_score": m["top_score"],
            "score_gap": m.get("score_gap"),
            "was_verified": was_verified,
            "verification_mode": m.get("verification_mode"),  # binary or topk
            "verification_status": verification.get("status"),
            "verification_confidence": verification.get("confidence"),
            "verification_reasoning": verification.get("reasoning"),
            "concept_changed": (
                was_verified and
                final_concept_id != (m["candidates"][0].get("concept_id") if m["candidates"] else None)
            ),
        }
        rows.append(row)

    return pd.DataFrame(rows)


# ============================================================================
# CLI ENTRY POINTS
# ============================================================================

def run_interactive(
    text: str,
    note: str,
    model: str = None,
    backend: str = "anthropic"
):
    """Run interactive verification on a single mention."""
    from concept_id_verification_agent.tools import get_tool_handlers

    print("\n" + "="*60)
    print("INTERACTIVE VERIFICATION")
    print(f"Backend: {backend}")
    print("="*60)

    # First, we need to get candidates from Stage 2
    # For interactive mode, we'll use the Qdrant search directly
    handlers = get_tool_handlers()

    # Inject the interactive note so context tools (expand_context, etc.) work
    handlers.notes["interactive"] = note

    # Extract left/right context around the mention for better embeddings
    mention_pos = note.lower().find(text.lower())
    context_left = ""
    context_right = ""
    if mention_pos != -1:
        context_left = note[max(0, mention_pos - 64):mention_pos].strip()
        context_right = note[mention_pos + len(text):mention_pos + len(text) + 64].strip()

    print(f"\nSearching for candidates for: '{text}'")
    search_result = handlers.search_similar_concepts(
        query_text=text,
        context_left=context_left,
        context_right=context_right,
        limit=5
    )

    if "error" in search_result:
        print(f"Error: {search_result['error']}")
        return

    candidates = search_result["results"]
    print(f"\nTop {len(candidates)} candidates:")
    for i, c in enumerate(candidates, 1):
        print(f"  {i}. {c['term']} ({c['concept_id']}) - score: {c['score']:.4f}")

    # Find mention position in note
    start = note.lower().find(text.lower())
    if start == -1:
        print(f"\nWarning: '{text}' not found in note, using position 0")
        start = 0
    end = start + len(text)

    print(f"\nRunning verification agent...")
    print(f"Model: {model or ('default for ' + backend)}")

    result = verify_single_sync(
        mention=text,
        candidates=candidates,
        note_text=note,
        start=start,
        end=end,
        note_id="interactive",
        model=model,
        backend=backend
    )

    print("\n" + "-"*60)
    print("VERIFICATION RESULT")
    print("-"*60)
    print(f"Status: {result.status}")
    print(f"Verified Concept: {result.verified_concept_id}")
    print(f"FSN: {result.verified_fsn}")
    print(f"Confidence: {result.confidence}")
    print(f"Reasoning: {result.reasoning}")
    print(f"Turns used: {result.turns_used}")
    print(f"Tools called: {result.tools_called}")

    if result.alternative_concept_id:
        print(f"Alternative: {result.alternative_concept_id}")

    if result.flag_reason:
        print(f"Flag reason: {result.flag_reason}")


def main():
    parser = argparse.ArgumentParser(
        description="Stage 3: LLM-based Concept ID Verification"
    )

    # Input/Output
    parser.add_argument(
        "--input", "-i",
        type=Path,
        default=None,
        help=f"Stage 2 output CSV (default: {DEFAULT_INPUT})"
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        default=None,
        help=f"Output CSV path (default: {DEFAULT_OUTPUT})"
    )

    # Interactive mode
    parser.add_argument(
        "--text",
        type=str,
        help="Mention text for interactive verification"
    )
    parser.add_argument(
        "--note",
        type=str,
        help="Clinical note text for interactive verification"
    )

    # Verification settings
    parser.add_argument(
        "--backend", "-b",
        type=str,
        default="ollama",
        choices=["ollama", "anthropic", "nvidia", "openai"],
        help="LLM backend: 'ollama' (local), 'anthropic' (Claude), 'nvidia' (NIM), or 'openai' (GPT). Default: ollama"
    )
    parser.add_argument(
        "--model", "-m",
        type=str,
        default=None,
        help=f"Model to use. Defaults: ollama={DEFAULT_OLLAMA_MODEL}, anthropic={DEFAULT_MODEL}, nvidia={DEFAULT_NVIDIA_MODEL}"
    )
    parser.add_argument(
        "--score-threshold",
        type=float,
        default=DEFAULT_SCORE_THRESHOLD,
        help=f"Verify predictions with score below this (default: {DEFAULT_SCORE_THRESHOLD})"
    )
    parser.add_argument(
        "--verify-all",
        action="store_true",
        help="Verify all predictions regardless of score"
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=5,
        help="Maximum concurrent API calls (default: 5)"
    )
    parser.add_argument(
        "--max-verifications",
        type=int,
        default=None,
        help="Maximum verifications (for testing/cost control)"
    )
    parser.add_argument(
        "--use-calibrated",
        action="store_true",
        help="Use calibrated scores for threshold comparison. "
             "Raw scores are overconfident (0.99 raw ≈ 84% actual accuracy). "
             "With this flag, --score-threshold is compared against calibrated probabilities."
    )
    parser.add_argument(
        "--gap-threshold",
        type=float,
        default=None,
        help="Only verify predictions where gap_1_2 <= this value (tight competition between top 2). "
             "Uses BINARY mode. Recommended: 0.005."
    )
    parser.add_argument(
        "--min-score-cutoff",
        type=float,
        default=DEFAULT_MIN_SCORE_CUTOFF,
        help=f"Skip verification for predictions below this score. "
             f"High FP rate at low scores - better to filter in post-processing. "
             f"Default: {DEFAULT_MIN_SCORE_CUTOFF} (60%% FP rate below this)."
    )

    # Batching arguments
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Process mentions in batches of this size. Useful for rate limits and resumability."
    )
    parser.add_argument(
        "--start-row",
        type=int,
        default=0,
        help="Start processing from this mention index (0-based). Use with --batch-size for resumability."
    )
    parser.add_argument(
        "--autosave-interval",
        type=int,
        default=100,
        help="Save checkpoint every N verifications (default: 100). Set to 0 to disable."
    )

    args = parser.parse_args()

    # Check for API keys
    if args.backend == "anthropic" and not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERROR: ANTHROPIC_API_KEY environment variable not set")
        print("Set it with: export ANTHROPIC_API_KEY=your-key-here")
        print("Or use Ollama backend: --backend ollama")
        sys.exit(1)

    if args.backend == "nvidia" and not os.environ.get("NVIDIA_API_KEY"):
        print("ERROR: NVIDIA_API_KEY environment variable not set")
        print("Get a free API key from: https://build.nvidia.com")
        print("Then set it with: export NVIDIA_API_KEY=your-key-here")
        print("Or use Ollama backend: --backend ollama")
        sys.exit(1)

    if args.backend == "openai" and not os.environ.get("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY environment variable not set")
        print("Get an API key from: https://platform.openai.com")
        print("Then set it with: export OPENAI_API_KEY=your-key-here")
        print("Or use Ollama backend: --backend ollama")
        sys.exit(1)

    # Interactive mode
    if args.text:
        note = args.note or f"Patient presents with {args.text}. No other symptoms noted."
        run_interactive(args.text, note, args.model, args.backend)
        return

    # Batch mode
    input_path = args.input or DEFAULT_INPUT
    output_path = args.output or DEFAULT_OUTPUT

    if not input_path.exists():
        print(f"ERROR: Input file not found: {input_path}")
        sys.exit(1)

    # Create output directory
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("\n" + "="*60)
    print("STAGE 3: CONCEPT ID VERIFICATION (TOPK=5)")
    print(f"Backend: {args.backend}")
    print("="*60)
    print(f"\nInput: {input_path}")
    print(f"Output: {output_path}")
    print(f"\nVerification Strategy:")
    print(f"  Mode: TOPK=5 (present top 5 candidates to LLM)")
    print(f"  Verify: {args.min_score_cutoff} <= score < {args.score_threshold} ({'calibrated' if args.use_calibrated else 'raw'})")
    print(f"  Skip below {args.min_score_cutoff}: High FP rate, not worth verification")
    print(f"  Skip above {args.score_threshold}: High confidence, unlikely to improve")

    # Load data
    print("\nLoading Stage 2 output...")
    df = load_stage2_output(input_path)
    print(f"  Loaded {len(df)} rows")

    print("\nLoading clinical notes...")
    notes = load_notes()
    print(f"  Loaded {len(notes)} notes")

    # Group by mention
    print("\nGrouping candidates by mention...")
    mentions = group_candidates_by_mention(df)
    print(f"  {len(mentions)} unique mentions")

    # Apply batching if specified
    total_mentions = len(mentions)
    start_row = args.start_row
    batch_size = args.batch_size

    if batch_size is not None:
        end_row = min(start_row + batch_size, total_mentions)
        print(f"\nBatching: processing mentions {start_row} to {end_row - 1} (batch size: {batch_size})")
        mentions = mentions[start_row:end_row]
    elif start_row > 0:
        print(f"\nStarting from mention {start_row}")
        mentions = mentions[start_row:]

    if not mentions:
        print("No mentions to process in this batch.")
        sys.exit(0)

    # Checkpoint path for auto-saving
    checkpoint_path = output_path.with_name(f"{output_path.stem}_checkpoint{output_path.suffix}")
    if args.autosave_interval > 0:
        print(f"\nAuto-save enabled: saving every {args.autosave_interval} verifications to {checkpoint_path}")

    # Run verification
    mentions = asyncio.run(verify_mentions(
        mentions=mentions,
        notes=notes,
        model=args.model,
        backend=args.backend,
        score_threshold=args.score_threshold,
        verify_all=args.verify_all,
        concurrency=args.concurrency,
        max_verifications=args.max_verifications,
        use_calibrated=args.use_calibrated,
        min_score_cutoff=args.min_score_cutoff,
        gap_threshold=args.gap_threshold,
        checkpoint_path=checkpoint_path if args.autosave_interval > 0 else None,
        autosave_interval=args.autosave_interval if args.autosave_interval > 0 else 100,
    ))

    # Convert to DataFrame and save
    result_df = mentions_to_dataframe(mentions)

    # Add batch info to output filename if batching is enabled
    if batch_size is not None:
        batch_output_path = output_path.with_name(
            f"{output_path.stem}_batch{start_row}-{start_row + len(result_df)}{output_path.suffix}"
        )
        print(f"\nSaving batch results to {batch_output_path}")
        result_df.to_csv(batch_output_path, index=False)
        print(f"(Use --start-row {start_row + len(result_df)} for next batch)")
    else:
        print(f"\nSaving results to {output_path}")
        result_df.to_csv(output_path, index=False)

    # Summary statistics
    verified_count = result_df["was_verified"].sum()
    changed_count = result_df["concept_changed"].sum() if "concept_changed" in result_df.columns else 0

    print("\n" + "-"*60)
    print("SUMMARY")
    print("-"*60)
    if batch_size is not None:
        print(f"Batch: {start_row} - {start_row + len(result_df) - 1} of {total_mentions} total mentions")
        remaining = total_mentions - (start_row + len(result_df))
        if remaining > 0:
            print(f"Remaining: {remaining} mentions")
    print(f"Mentions in this run: {len(result_df)}")
    print(f"Verified by LLM: {verified_count}")
    print(f"Concepts changed: {changed_count}")

    if verified_count > 0:
        # Mode breakdown
        mode_counts = result_df[result_df["was_verified"]]["verification_mode"].value_counts()
        print("\nVerification mode breakdown:")
        for mode, count in mode_counts.items():
            print(f"  {mode}: {count}")

        # Confidence distribution
        confidence_counts = result_df[result_df["was_verified"]]["verification_confidence"].value_counts()
        print("\nConfidence distribution:")
        for conf, count in confidence_counts.items():
            print(f"  {conf}: {count}")


if __name__ == "__main__":
    main()
