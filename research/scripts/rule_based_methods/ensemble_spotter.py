#!/usr/bin/env python3
"""
Ensemble spotter combining Aho-Corasick surface forms + regex pattern rules.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import pandas as pd

from ahocorasick_spotter import (
    AhoCorasickSpotter,
    extract_surface_forms,
    evaluate_spans,
    TRAIN_NOTES,
    TRAIN_ANN,
    TEST_NOTES,
    TEST_ANN,
)
from pattern_rules import PatternSpotter

OUTPUT_DIR = Path("research/results/ahocorasick_output/ensemble_output_test")


def merge_spans(spans1: List[Dict], spans2: List[Dict], strategy: str = "keep_all") -> List[Dict]:
    """
    Merge two span lists.
    
    strategy:
        "keep_all" - dedupe exact duplicates only, keep overlaps (best for eval)
        "keep_longest" - remove overlaps, keep longest span
    """
    all_spans = spans1 + spans2
    if not all_spans:
        return []
    
    if strategy == "keep_all":
        uniq = {}
        for s in all_spans:
            key = (s["note_id"], s["start"], s["end"])
            if key not in uniq:
                uniq[key] = s
        return sorted(uniq.values(), key=lambda m: (m["start"], m["end"]))
    
    elif strategy == "keep_longest":
        all_spans.sort(key=lambda m: (m["start"], -(m["end"] - m["start"])))
        kept = []
        for span in all_spans:
            overlaps = any(
                not (span["end"] <= k["start"] or k["end"] <= span["start"])
                for k in kept
            )
            if not overlaps:
                kept.append(span)
        return sorted(kept, key=lambda m: m["start"])
    
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


class EnsembleSpotter:
    
    def __init__(
        self,
        surface_forms: Set[str],
        require_boundaries: bool = True,
        boundary_chars: Set[str] = None
    ):
        # Aho-Corasick for surface forms
        self.aho = AhoCorasickSpotter(
            require_boundaries=require_boundaries,
            boundary_chars=boundary_chars
        )
        self.aho.add_forms(surface_forms)
        self.aho.build()
        
        # Pattern rules for edge cases
        self.patterns = PatternSpotter()
    
    def spot(self, text: str, note_id: str = "", strategy: str = "keep_all") -> List[Dict]:
        # Get spans from both
        aho_spans = self.aho.spot(text, note_id)
        
        pattern_matches = self.patterns.spot(text)
        pattern_spans = [
            {"note_id": note_id, "start": m.start, "end": m.end, "text": m.text}
            for m in pattern_matches
        ]
        
        # Merge and deduplicate
        return merge_spans(aho_spans, pattern_spans, strategy=strategy)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-length", type=int, default=1)
    parser.add_argument("--no-word-boundary", action="store_true")
    parser.add_argument("--hyphen-not-boundary", action="store_true")
    parser.add_argument("--eval-on-train", action="store_true")
    parser.add_argument("--strategy", type=str, default="keep_all",
                        choices=["keep_all", "keep_longest"],
                        help="Merge strategy: keep_all (best for eval) or keep_longest")
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    output_dir = Path(args.output_dir) if args.output_dir else OUTPUT_DIR
    
    print("\n" + "=" * 70)
    print("ENSEMBLE SPOTTER (Aho-Corasick + Pattern Rules)")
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
        print("\n  Hyphen NOT treated as word boundary")
    
    # Build ensemble
    print("\n" + "=" * 70)
    print("BUILDING ENSEMBLE")
    print("=" * 70)
    
    spotter = EnsembleSpotter(
        surface_forms=surface_forms,
        require_boundaries=not args.no_word_boundary,
        boundary_chars=boundary_chars
    )
    print("  Aho-Corasick + PatternSpotter ready")
    
    # Choose eval set
    if args.eval_on_train:
        print(f"\nEvaluating on TRAINING data")
        eval_notes = train_notes
        eval_ann = train_ann
        prefix = "train"
    elif TEST_NOTES.exists():
        print(f"\nUsing test set")
        eval_notes = pd.read_csv(TEST_NOTES)
        eval_ann = pd.read_csv(TEST_ANN) if TEST_ANN.exists() else None
        prefix = "test"
    else:
        print("\nTest set not found - using training set")
        eval_notes = train_notes
        eval_ann = train_ann
        prefix = "train"

    # Spot
    print("\n" + "=" * 70)
    print(f"SPOTTING MENTIONS (strategy={args.strategy})")
    print("=" * 70)
    
    all_preds = []
    for _, row in eval_notes.iterrows():
        matches = spotter.spot(row["text"], note_id=row["note_id"], strategy=args.strategy)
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
    
    # Save
    output_dir.mkdir(parents=True, exist_ok=True)
    
    preds_path = output_dir / f"ensemble_spans_{prefix}.csv"
    preds_df.to_csv(preds_path, index=False)
    
    stats = {"extraction": ext_stats, "evaluation": eval_results}
    stats_path = output_dir / f"ensemble_stats_{prefix}.json"
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    
    print(f"\n\nOutputs saved to {output_dir}/")
    print("=" * 70)


if __name__ == "__main__":
    main()

#  python research/scripts/rule_based_methods/ensemble_spotter.py 
