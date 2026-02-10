"""Extract SNOMED CT terms from RF2 files.

Usage:
    extract-terms

Creates data/terms.parquet from SNOMED RF2 concept and description files.
"""

from pathlib import Path

from ..config import load_config
from ..data import extract_snomed_terms, save_to_parquet


def main() -> None:
    """Extract SNOMED CT terms from RF2 files and save to parquet."""
    config = load_config()

    print("Extracting SNOMED CT terms from RF2 files...")
    print(f"  Concept file: {config.data.snomed.concept_file}")
    print(f"  Description file: {config.data.snomed.description_file}")

    terms = extract_snomed_terms(
        config.data.snomed.concept_file,
        config.data.snomed.description_file,
    )

    print(f"  Extracted {len(terms):,} terms")

    output_path = Path(config.data.terms_parquet)
    save_to_parquet(terms, output_path)

    print(f"  Saved to: {output_path}")
    print("Done!")


if __name__ == "__main__":
    main()
