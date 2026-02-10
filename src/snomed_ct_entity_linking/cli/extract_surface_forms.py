"""Extract surface forms from training annotations for Aho-Corasick matching.

Usage:
    extract-surface-forms [--output data/surface_forms.json]

Extracts unique normalized surface forms from training annotations
and saves as JSON for API startup.
"""

import argparse
import json
from pathlib import Path

from ..config import load_config
from ..data import extract_surface_forms, load_annotations, load_notes


def main() -> None:
    """Extract surface forms from training data."""
    parser = argparse.ArgumentParser(description="Extract surface forms")
    parser.add_argument(
        "--output",
        default="data/surface_forms.json",
        help="Output path for surface forms JSON (default: data/surface_forms.json)",
    )
    parser.add_argument(
        "--min-length",
        type=int,
        default=2,
        help="Minimum surface form length (default: 2)",
    )
    args = parser.parse_args()

    config = load_config()

    print("Extracting surface forms from training data...")
    print(f"  Notes: {config.data.physionet.train_notes}")
    print(f"  Annotations: {config.data.physionet.train_annotations}")

    # Load data
    notes = load_notes(config.data.physionet.train_notes)
    print(f"  Loaded {len(notes):,} notes")

    annotations = load_annotations(config.data.physionet.train_annotations)
    print(f"  Loaded {len(annotations):,} annotations")

    # Extract surface forms
    surface_forms = extract_surface_forms(
        notes=notes,
        annotations=annotations,
        min_length=args.min_length,
    )

    print(f"  Extracted {len(surface_forms):,} unique surface forms")

    # Save as JSON list (sorted for reproducibility)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(sorted(surface_forms), f, indent=2)

    print(f"  Saved to: {output_path}")

    # Show sample
    if surface_forms:
        sample = sorted(surface_forms)[:10]
        print(f"\n  Sample forms: {sample}")

    print("Done!")


if __name__ == "__main__":
    main()
