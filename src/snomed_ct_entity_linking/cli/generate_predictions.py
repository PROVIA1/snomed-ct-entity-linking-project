"""Generate predictions on training/test data for evaluation.

Usage:
    generate-predictions --output data/train_predictions.csv
    generate-predictions --output data/test_predictions.csv --split test

Runs the mention detection pipeline (GLiNER + Aho-Corasick + filtering)
on clinical notes and saves predictions to CSV.
"""

import argparse
import csv
from pathlib import Path

from tqdm import tqdm

from ..config import load_config
from ..data import load_notes
from ..mention_detection import AhoCorasickSpotter, Gliner
from ..merging import deduplicate_spans, merge_predictions
from ..preprocessing import SpanFilter, SpanFilterConfig


def main() -> None:
    """Generate predictions on training or test data."""
    parser = argparse.ArgumentParser(description="Generate predictions")
    parser.add_argument(
        "--output",
        required=True,
        help="Output path for predictions CSV",
    )
    parser.add_argument(
        "--split",
        choices=["train", "test"],
        default="train",
        help="Data split to use (default: train)",
    )
    parser.add_argument(
        "--surface-forms",
        default=None,
        help="Path to surface_forms.json for Aho-Corasick (optional)",
    )
    parser.add_argument(
        "--gliner-threshold",
        type=float,
        default=0.5,
        help="GLiNER confidence threshold (default: 0.5)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Notes to process at a time (default: 1)",
    )
    args = parser.parse_args()

    config = load_config()

    # Select data split
    if args.split == "train":
        notes_path = config.data.physionet.train_notes
    else:
        notes_path = config.data.physionet.test_notes

    print("=" * 60)
    print("Generating Predictions")
    print("=" * 60)
    print(f"  Split: {args.split}")
    print(f"  Notes: {notes_path}")
    print(f"  Output: {args.output}")

    # Load notes
    print("\n1. Loading notes...")
    notes = load_notes(notes_path)
    print(f"   Loaded {len(notes):,} notes")

    # Build notes map for filtering
    notes_map = {n["note_id"]: n["text"] for n in notes}

    # Initialize GLiNER
    print("\n2. Loading GLiNER...")
    gliner = Gliner(threshold=args.gliner_threshold)
    gliner_labels = (
        config.api.gliner_labels if config.api else ["procedure", "finding", "body structure"]
    )
    print(f"   Labels: {gliner_labels}")

    # Initialize Aho-Corasick (optional)
    spotter = None
    surface_forms_path = args.surface_forms
    if surface_forms_path:
        print(f"\n3. Loading Aho-Corasick from {surface_forms_path}...")
        import json

        with open(surface_forms_path) as f:
            forms = set(json.load(f))
        spotter = AhoCorasickSpotter(require_boundaries=True)
        spotter.add_forms(forms)
        spotter.build()
        print(f"   Loaded {len(forms):,} surface forms")
    else:
        print("\n3. Skipping Aho-Corasick (no --surface-forms provided)")

    # Initialize filter
    print("\n4. Initializing span filter...")
    filter_config = SpanFilterConfig(
        filter_stopwords=True,
        filter_lab_values=True,
        filter_headers=True,
    )
    span_filter = SpanFilter(filter_config)

    # Process notes
    print("\n5. Processing notes...")
    all_predictions = []

    for note in tqdm(notes, desc="Processing"):
        note_id = note["note_id"]
        text = note["text"]

        if not text or not text.strip():
            continue

        # GLiNER predictions
        gliner_preds = gliner.predict(text, labels=gliner_labels)
        gliner_spans = [
            {
                "note_id": note_id,
                "start": p.start,
                "end": p.end,
                "text": p.text,
                "source": "gliner",
            }
            for p in gliner_preds
        ]

        # Aho-Corasick predictions
        aho_spans = []
        if spotter:
            aho_matches = spotter.spot(text, note_id=note_id)
            aho_spans = [{**m, "source": "aho"} for m in aho_matches]

        # Merge predictions
        if gliner_spans or aho_spans:
            sources = []
            preds_list = []
            if gliner_spans:
                sources.append("gliner")
                preds_list.append(gliner_spans)
            if aho_spans:
                sources.append("aho")
                preds_list.append(aho_spans)

            merged = merge_predictions(preds_list, sources)
            deduped, _ = deduplicate_spans(merged, strategy="longest_wins")

            # Filter
            kept, _ = span_filter.filter(deduped, notes_map)

            all_predictions.extend(kept)

    print(f"   Generated {len(all_predictions):,} predictions")

    # Save to CSV
    print("\n6. Saving predictions...")
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["note_id", "start", "end", "text"])
        writer.writeheader()
        for pred in all_predictions:
            writer.writerow(
                {
                    "note_id": pred["note_id"],
                    "start": pred["start"],
                    "end": pred["end"],
                    "text": pred["text"],
                }
            )

    print(f"   Saved to: {output_path}")
    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)


if __name__ == "__main__":
    main()
