#!/usr/bin/env python3
"""
Aho-Corasick Surface Form Spotter for SNOMED Entity Linking - Stage 1
======================================================================

Extracts surface forms from training annotations and spots them in test notes.
This is ONLY for span detection - no concept linking.

Key design:
- Normalizes BOTH patterns AND search text (whitespace collapsed to single space)
- Tracks original character positions for accurate span output  
- Configurable word boundary characters

Usage:
    python ahocorasick_spotter.py [--min-length N] [--no-word-boundary]
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import ahocorasick
import pandas as pd

# Paths - using data/ directory
TRAIN_NOTES = Path("research/data/mimic-iv_notes_training_set.csv")
TRAIN_ANN = Path("research/data/train_annotations.csv")
TEST_NOTES = Path("research/data/mimic-iv_notes_test_set.csv")
TEST_ANN = Path("research/data/test_annotations.csv")
OUTPUT_DIR = Path("research/results/ahocorasick_output")

def normalize_whitespace(text: str) -> str:
    """Normalize all whitespace (newlines, tabs, multiple spaces) to single space."""
    return re.sub(r'\s+', ' ', text).strip()


def build_normalization_map(text: str) -> Tuple[str, List[int]]:
    """
    Normalize text and build a mapping from normalized positions back to original positions.
    
    Returns:
        normalized_text: Text with whitespace normalized (multiple ws -> single space)
        position_map: List where position_map[norm_idx] = original_idx
    """
    normalized = []
    position_map = []
    
    i = 0
    prev_was_space = False
    
    while i < len(text):
        char = text[i]
        
        if char in ' \t\n\r':
            if not prev_was_space:
                normalized.append(' ')
                position_map.append(i)
                prev_was_space = True
        else:
            normalized.append(char)
            position_map.append(i)
            prev_was_space = False
        
        i += 1
    
    return ''.join(normalized), position_map


def extract_surface_forms(
    notes_df: pd.DataFrame,
    ann_df: pd.DataFrame,
    min_length: int = 1
) -> Tuple[Set[str], Dict]:
    """
    Extract unique surface forms from training annotations.
    
    Surface forms are normalized (whitespace collapsed) and lowercased.
    """
    print("=" * 70)
    print("EXTRACTING SURFACE FORMS")
    print("=" * 70)
    
    note_text = dict(zip(notes_df["note_id"], notes_df["text"]))
    surface_forms: Set[str] = set()
    form_examples: Dict[str, str] = {}
    
    stats = {
        "total_annotations": len(ann_df), 
        "valid": 0, 
        "skipped_short": 0,
        "skipped_invalid": 0
    }
    
    for _, row in ann_df.iterrows():
        text = note_text.get(row["note_id"], "")
        start, end = int(row["start"]), int(row["end"])
        
        if start < 0 or end > len(text) or start >= end:
            stats["skipped_invalid"] += 1
            continue
        
        mention = text[start:end]
        normalized = normalize_whitespace(mention).strip().lower()
        
        if len(normalized) < min_length or not normalized:
            stats["skipped_short"] += 1
            continue
        
        surface_forms.add(normalized)
        if normalized not in form_examples:
            form_examples[normalized] = mention
        stats["valid"] += 1
    
    stats["unique_forms"] = len(surface_forms)
    
    print(f"\n  Total annotations:    {stats['total_annotations']:,}")
    print(f"  Valid extractions:    {stats['valid']:,}")
    print(f"  Unique surface forms: {stats['unique_forms']:,}")
    
    lengths = [len(sf) for sf in surface_forms]
    short = sum(1 for l in lengths if l <= 3)
    with_space = sum(1 for sf in surface_forms if ' ' in sf)
    print(f"  Short forms (<=3ch):  {short:,}")
    print(f"  Multi-word forms:     {with_space:,}")
    
    # Show examples with whitespace normalization
    print("\n  Sample multi-word forms:")
    multiword = [(sf, form_examples[sf]) for sf in surface_forms if ' ' in sf][:5]
    for norm, orig in multiword:
        orig_display = orig.replace('\n', '\\n')[:40]
        print(f"    '{orig_display}' -> '{norm[:40]}'")
    
    return surface_forms, stats


class AhoCorasickSpotter:
    """
    Aho-Corasick automaton for span detection with proper normalization.
    
    - Patterns stored normalized (whitespace collapsed, lowercase)
    - Search text normalized before matching
    - Position mapping tracks original character positions
    """
    
    DEFAULT_BOUNDARY = set(' \t\n\r.,;:!?()[]{}"\'-/\\<>|@#$%^&*+=~`')
    
    def __init__(
        self, 
        require_boundaries: bool = True,
        boundary_chars: Set[str] = None
    ):
        self.automaton = ahocorasick.Automaton()
        self.forms: Set[str] = set()
        self.require_boundaries = require_boundaries
        self.boundary_chars = boundary_chars if boundary_chars is not None else self.DEFAULT_BOUNDARY
        self._built = False
    
    def add_forms(self, forms: Set[str]):
        """Add normalized surface forms to the automaton."""
        self.forms = forms
        for form in forms:
            self.automaton.add_word(form, form)
        print(f"\n  Added {len(forms):,} patterns")
    
    def build(self):
        """Build the automaton."""
        self.automaton.make_automaton()
        self._built = True
        print("  Automaton built")
    
    def _is_boundary(self, text: str, pos: int, before: bool) -> bool:
        """Check if position is at a word boundary in the ORIGINAL text."""
        if before:
            return pos == 0 or text[pos - 1] in self.boundary_chars
        return pos >= len(text) or text[pos] in self.boundary_chars
    
    def spot(self, text: str, note_id: str = "") -> List[Dict]:
        """
        Find all surface form spans in text.
        
        Process:
        1. Normalize the text (collapse whitespace)
        2. Build position map from normalized -> original
        3. Run Aho-Corasick on normalized lowercase text
        4. Map matches back to original positions
        5. Check word boundaries in original text
        
        Returns:
            List of {note_id, start, end, text} with ORIGINAL positions
        """
        if not self._built:
            raise RuntimeError("Automaton not built")
        
        # Normalize and build position map
        normalized_text, position_map = build_normalization_map(text)
        normalized_lower = normalized_text.lower()
        
        matches = []
        
        for end_idx, form in self.automaton.iter(normalized_lower):
            norm_start = end_idx - len(form) + 1
            norm_end = end_idx + 1
            
            if norm_start >= len(position_map):
                continue
            
            # Map normalized positions back to original
            orig_start = position_map[norm_start]
            
            # Find original end by walking through original text
            # consuming characters that match the normalized form
            # Walk original text and  verify it matches `form`
            # where any whitespace run in original == single ' ' in form.
            orig_end = orig_start
            j = 0  # index into `form`

            while j < len(form) and orig_end < len(text):
                fch = form[j]
                och = text[orig_end]

                if fch == ' ':
                    # We expect at least one whitespace char in the original here
                    if och not in ' \t\n\r':
                        break  # mismatch
                    # Skip the whole whitespace run in original, but consume ONE space in form
                    while orig_end < len(text) and text[orig_end] in ' \t\n\r':
                        orig_end += 1
                    j += 1
                    continue

                # For non-space: must match character (case-insensitive)
                if och in ' \t\n\r':
                    break  # mismatch (form expects a real char here)
                if och.lower() != fch:
                    break  # mismatch

                orig_end += 1
                j += 1

            # If we didn't consume the full form, reject this match
            if j != len(form):
                continue

            
            # Word boundary check in original text
            if self.require_boundaries:
                if not self._is_boundary(text, orig_start, before=True):
                    continue
                if not self._is_boundary(text, orig_end, before=False):
                    continue
            
            matches.append({
                "note_id": note_id,
                "start": orig_start,
                "end": orig_end,
                "text": text[orig_start:orig_end]
            })
        
        # Filter overlaps - keep longest spans
        if matches:
            matches.sort(key=lambda m: (-(m["end"] - m["start"]), m["start"]))
            kept = []
            for m in matches:
                overlaps = any(
                    not (m["end"] <= k["start"] or k["end"] <= m["start"])
                    for k in kept
                )
                if not overlaps:
                    kept.append(m)
            matches = sorted(kept, key=lambda m: m["start"])
        
        return matches


def evaluate_spans(preds_df: pd.DataFrame, ann_df: pd.DataFrame) -> Dict:
    """Evaluate span detection: exact match and partial match (IoU >= 0.5)."""
    print("\n" + "=" * 70)
    print("SPAN DETECTION EVALUATION")
    print("=" * 70)
    
    gold_by_note = defaultdict(list)
    for _, r in ann_df.iterrows():
        gold_by_note[r["note_id"]].append((int(r["start"]), int(r["end"])))
    
    pred_by_note = defaultdict(list)
    for _, r in preds_df.iterrows():
        pred_by_note[r["note_id"]].append((int(r["start"]), int(r["end"])))
    
    total_gold = total_pred = exact_matches = partial_matches = 0
    
    for note_id, golds in gold_by_note.items():
        preds = pred_by_note.get(note_id, [])
        total_gold += len(golds)
        total_pred += len(preds)
        
        for g_start, g_end in golds:
            g_len = g_end - g_start
            best_iou = 0
            best_exact = False
            
            for p_start, p_end in preds:
                if p_start == g_start and p_end == g_end:
                    best_exact = True
                    break
                
                inter = max(0, min(g_end, p_end) - max(g_start, p_start))
                union = g_len + (p_end - p_start) - inter
                iou = inter / union if union > 0 else 0
                best_iou = max(best_iou, iou)
            
            if best_exact:
                exact_matches += 1
            elif best_iou >= 0.5:
                partial_matches += 1
    
    precision = exact_matches / total_pred if total_pred else 0
    recall_exact = exact_matches / total_gold if total_gold else 0
    recall_partial = (exact_matches + partial_matches) / total_gold if total_gold else 0
    f1 = 2 * precision * recall_exact / (precision + recall_exact) if (precision + recall_exact) else 0
    
    results = {
        "gold_spans": total_gold,
        "predicted_spans": total_pred,
        "exact_matches": exact_matches,
        "partial_matches": partial_matches,
        "missed": total_gold - exact_matches - partial_matches,
        "precision": round(precision, 4),
        "recall_exact": round(recall_exact, 4),
        "recall_partial": round(recall_partial, 4),
        "f1_exact": round(f1, 4)
    }
    
    print(f"\n  Gold spans:       {total_gold:,}")
    print(f"  Predicted spans:  {total_pred:,}")
    print(f"  Exact matches:    {exact_matches:,}")
    print(f"  Partial matches:  {partial_matches:,} (IoU >= 0.5)")
    print(f"  Missed:           {results['missed']:,}")
    print(f"\n  Precision:        {precision:.4f}")
    print(f"  Recall (exact):   {recall_exact:.4f}")
    print(f"  Recall (partial): {recall_partial:.4f}")
    print(f"  F1 (exact):       {f1:.4f}")
    
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-length", type=int, default=1)
    parser.add_argument("--no-word-boundary", action="store_true")
    parser.add_argument("--hyphen-not-boundary", action="store_true",
                        help="Don't treat hyphen as boundary (for 'non-small-cell' etc)")
    parser.add_argument("--eval-notes", type=str, default=None,
                        help="Path to evaluation notes CSV (default: test set or train if test missing)")
    parser.add_argument("--eval-ann", type=str, default=None,
                        help="Path to evaluation annotations CSV")
    parser.add_argument("--eval-on-train", action="store_true",
                        help="Force evaluation on training data (for error analysis)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory (default: research/results/ahocorasick_output)")
    args = parser.parse_args()

    # Set output directory
    output_dir = Path(args.output_dir) if args.output_dir else OUTPUT_DIR
    
    print("\n" + "=" * 70)
    print("AHO-CORASICK SURFACE FORM SPOTTER (Stage 1)")
    print("=" * 70)
    
    # Load training data
    print(f"\nLoading training data...")
    train_notes = pd.read_csv(TRAIN_NOTES)
    train_ann = pd.read_csv(TRAIN_ANN)
    print(f"  {len(train_notes)} notes, {len(train_ann)} annotations")
    
    # Extract surface forms
    surface_forms, ext_stats = extract_surface_forms(
        train_notes, train_ann, args.min_length
    )
    
    # Configure boundaries
    boundary_chars = AhoCorasickSpotter.DEFAULT_BOUNDARY.copy()
    if args.hyphen_not_boundary:
        boundary_chars.discard('-')
        print("\n  Note: Hyphen NOT treated as word boundary")
    
    # Build spotter
    print("\n" + "=" * 70)
    print("BUILDING AUTOMATON")
    print("=" * 70)
    
    spotter = AhoCorasickSpotter(
        require_boundaries=not args.no_word_boundary,
        boundary_chars=boundary_chars
    )
    spotter.add_forms(surface_forms)
    spotter.build()
    
    # Choose eval set
    if args.eval_on_train:
        # Force evaluation on training data (for error analysis)
        print(f"\nEvaluating on TRAINING data (--eval-on-train)")
        eval_notes = train_notes
        eval_ann = train_ann
        prefix = "train"
    elif args.eval_notes:
        # Custom eval paths provided
        print(f"\nUsing custom eval set: {args.eval_notes}")
        eval_notes = pd.read_csv(args.eval_notes)
        eval_ann = pd.read_csv(args.eval_ann) if args.eval_ann else None
        prefix = "custom"
    elif TEST_NOTES.exists():
        print(f"\nUsing test set: {TEST_NOTES}")
        eval_notes = pd.read_csv(TEST_NOTES)
        eval_ann = pd.read_csv(TEST_ANN) if TEST_ANN.exists() else None
        prefix = "test"
    else:
        print("\nTest set not found - using training set")
        eval_notes = train_notes
        eval_ann = train_ann
        prefix = "train"

    # Spot mentions
    print("\n" + "=" * 70)
    print("SPOTTING MENTIONS")
    print("=" * 70)
    
    all_preds = []
    for _, row in eval_notes.iterrows():
        matches = spotter.spot(row["text"], note_id=row["note_id"])
        all_preds.extend(matches)
    
    preds_df = pd.DataFrame(all_preds)
    print(f"\n  {len(eval_notes)} notes -> {len(preds_df)} predicted spans")
    
    if not preds_df.empty:
        print("\n  Sample predictions:")
        for _, p in preds_df.head(10).iterrows():
            text_display = p['text'].replace('\n', '\\n')[:50]
            print(f"    [{p['start']:5d}-{p['end']:5d}] '{text_display}'")
    
    # Evaluate
    eval_results = {}
    if eval_ann is not None:
        eval_results = evaluate_spans(preds_df, eval_ann)
    
    # Save outputs
    output_dir.mkdir(parents=True, exist_ok=True)
    
    preds_path = output_dir / f"spotted_spans_{prefix}.csv"
    preds_df.to_csv(preds_path, index=False)
    
    forms_path = output_dir / "surface_forms_list.txt"
    with open(forms_path, "w") as f:
        for form in sorted(surface_forms):
            f.write(form + "\n")
    
    stats = {"extraction": ext_stats, "evaluation": eval_results}
    stats_path = output_dir / f"spotter_stats_{prefix}.json"
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    
    print(f"\n\nOutputs saved to {output_dir}/")
    print("=" * 70)
    
    return spotter, preds_df, surface_forms


if __name__ == "__main__":
    main()

# python research/scripts/rule_based_methods/ahocorasick_spotter.py
# python research/scripts/rule_based_methods/ahocorasick_spotter.py --min-length 4

# python research/scripts/rule_based_methods/ahocorasick_spotter.py \
#    --min-length 2 \
#    --hyphen-not-boundary


# python research/scripts/rule_based_methods/ahocorasick_spotter.py \
#     --eval-notes research/data/mimic-iv_notes_training_set.csv \
#     --eval-ann research/data/train_annotations.csv \
#     --output-dir research/results/ahocorasick_output/output_train \
#       --min-length 2