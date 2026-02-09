#!/usr/bin/env python3
"""
GLiNER Inference Script for Stage 1 - Span Detection.

Usage:
    python gliner_inference.py --notes <notes.csv> --output <output.csv>
    python gliner_inference.py --notes <notes.csv> --output <output.csv> --model <model_dir>
"""

import argparse
import json
import re
from pathlib import Path
from typing import List, Dict, Any

import pandas as pd
import torch
from gliner import GLiNER

# Default paths (run from project root)
DEFAULT_MODEL_DIR = Path("research/models/gliner/final_model")
DEFAULT_THRESHOLD = 0.5

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Punctuation sets for span snapping
TRAIL_PUNCT = set(".,;:!?)]}>\"'")
LEAD_PUNCT = set("([<{\"'")

_ws_re = re.compile(r"\s+")


def normalize_mention(m: str) -> str:
    m = m.strip()
    m = _ws_re.sub(" ", m)
    return m


def snap_span(text: str, st: int, en: int) -> tuple:
    """
    Align offsets with the actual surface form:
    - trims leading/trailing whitespace
    - (optionally) trims leading/trailing punctuation
    Returns (new_start, new_end, raw_mention).
    """
    if st >= en:
        return st, en, ""

    # trim leading whitespace
    while st < en and text[st].isspace():
        st += 1
    # trim trailing whitespace
    while en > st and text[en - 1].isspace():
        en -= 1

    # optional: trim leading punct (if your gold excludes it)
    while st < en and text[st] in LEAD_PUNCT:
        st += 1
        while st < en and text[st].isspace():
            st += 1

    # trim trailing punct (common source of +2/+3 end drift)
    while en > st and text[en - 1] in TRAIL_PUNCT:
        en -= 1
        while en > st and text[en - 1].isspace():
            en -= 1

    return st, en, text[st:en]


def prune_overlapping_spans(preds: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Greedy non-overlap pruning: longest span wins.
    Ties broken by earlier start position.
    """
    # Sort by length (longest first), then start position
    preds = sorted(preds, key=lambda p: (-(int(p["end"]) - int(p["start"])), int(p["start"])))

    chosen = []
    kept_intervals = []
    for p in preds:
        st, en = int(p["start"]), int(p["end"])
        if en <= st:
            continue

        # Check overlap with already kept intervals
        overlaps = any(st < ke and ks < en for ks, ke in kept_intervals)
        if not overlaps:
            chosen.append(p)
            kept_intervals.append((st, en))

    chosen.sort(key=lambda p: (int(p["start"]), int(p["end"])))
    return chosen


def chunk_text_char_windows(text: str, max_chars: int = 8000, overlap: int = 800) -> List[tuple]:
    """
    Returns list of (chunk_start, chunk_end, chunk_text).
    Choose max_chars so GLiNER doesn't truncate internally.
    """
    n = len(text)
    out = []
    step = max_chars - overlap
    s = 0
    while s < n:
        e = min(s + max_chars, n)
        out.append((s, e, text[s:e]))
        if e == n:
            break
        s += step
    return out


def extract_mentions_from_text(text: str, gliner, labels: List[str], threshold: float) -> List[Dict[str, Any]]:
    """Extract mentions from a single text string. Returns list of mention dicts."""
    if not isinstance(text, str) or not text.strip():
        return []

    all_preds = []

    for c_start, _, c_text in chunk_text_char_windows(text):
        preds_chunk = gliner.predict_entities(
            c_text, labels=labels, threshold=threshold
        )
        for p in preds_chunk:
            st = int(p["start"]) + c_start
            en = int(p["end"]) + c_start
            st, en, _ = snap_span(text, st, en)
            if st < en:
                all_preds.append({**p, "start": st, "end": en})

    preds = prune_overlapping_spans(all_preds)

    mentions = []
    for p in preds:
        st, en = p["start"], p["end"]
        mentions.append({
            "start": st,
            "end": en,
            "mention": normalize_mention(text[st:en]),
            "graph_type": p["label"],
            "mention_score": p.get("score", 0.0),
        })

    return mentions


def run_stage1(notes: pd.DataFrame, gliner, labels, threshold: float) -> pd.DataFrame:
    """Run GLiNER inference on a DataFrame of notes."""
    rows = []

    for _, r in notes.iterrows():
        note_id = str(r["note_id"])
        text = r["text"]

        mentions = extract_mentions_from_text(text, gliner, labels, threshold)
        for m in mentions:
            rows.append({
                "note_id": note_id,
                **m
            })

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="GLiNER Inference for Stage 1")
    parser.add_argument("--notes", required=True, help="Path to notes CSV")
    parser.add_argument("--output", required=True, help="Output predictions CSV")
    parser.add_argument("--model", default=None, help="Path to GLiNER model directory")
    parser.add_argument("--entity_types", default=None, help="Path to entity_types.json")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="GLiNER threshold")
    args = parser.parse_args()

    model_dir = Path(args.model) if args.model else DEFAULT_MODEL_DIR
    entity_types_path = Path(args.entity_types) if args.entity_types else model_dir / "entity_types.json"

    print(f"\nGLiNER Inference")
    print(f"{'='*60}")
    print(f"Device: {DEVICE}")
    print(f"Model: {model_dir}")
    print(f"Entity types: {entity_types_path}")
    print(f"Threshold: {args.threshold}")
    print(f"Notes: {args.notes}")

    # Load model
    print("\nLoading GLiNER model...")
    gliner = GLiNER.from_pretrained(str(model_dir))
    gliner.eval()
    if DEVICE == "cuda":
        gliner.to("cuda")

    # Load entity types
    with open(entity_types_path, "r", encoding="utf-8") as f:
        labels = json.load(f)
    print(f"Entity types: {labels}")

    # Load notes
    notes = pd.read_csv(args.notes)
    assert "note_id" in notes.columns and "text" in notes.columns
    print(f"Notes: {len(notes):,}")

    # Run inference
    print("\nRunning inference...")
    preds = run_stage1(notes, gliner, labels, args.threshold)
    print(f"Predictions: {len(preds):,}")

    # Save
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    preds.to_csv(output_path, index=False)
    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()


# python research/scripts/stage_1/Gliner/gliner_inference.py \
#     --notes research/data/mimic-iv_notes_test_set.csv \
#     --output research/results/gliner_output/gliner_test_predictions.csv
