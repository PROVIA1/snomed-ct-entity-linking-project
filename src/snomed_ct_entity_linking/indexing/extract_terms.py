"""
Extract SNOMED-CT terms from RF2 release files.

Creates a flat parquet file of terms suitable for indexing.
"""

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

from snomed_ct_entity_linking.config import get_config

# Semantic tags to include (clinical concepts)
DEFAULT_SEMANTIC_TAGS = {
    "procedure",
    "body structure",
    "finding",
    "disorder",
    "morphologic abnormality",
    "regime/therapy",
    "cell structure",
}

# SNOMED description type IDs
FSN_TYPE = "900000000000003001"  # Fully Specified Name
SYN_TYPE = "900000000000013009"  # Synonym


def find_description_file(rf2_root: Path) -> Path:
    """
    Find RF2 Description file, preferring Snapshot > English.

    Args:
        rf2_root: Root directory of RF2 release

    Returns:
        Path to description file
    """
    desc_files = sorted(rf2_root.rglob("*_Description_*.txt"))
    if not desc_files:
        raise FileNotFoundError(f"No '*_Description_*.txt' file found under {rf2_root}")

    # Prefer snapshot files
    snapshot_files = [
        p
        for p in desc_files
        if ("snapshot" in p.name.lower()) or any("snapshot" in part.lower() for part in p.parts)
    ]
    candidates = snapshot_files if snapshot_files else desc_files

    # Prefer English files
    english = [p for p in candidates if "snapshot-en" in p.name.lower() or "_en_" in p.name.lower()]
    return english[0] if english else candidates[0]


def extract_semantic_tag(term: str) -> str | None:
    """
    Extract semantic tag from FSN.

    Example: 'Myocardial infarction (disorder)' -> 'disorder'
    """
    m = re.search(r"\(([^)]+)\)$", term)
    return m.group(1).strip() if m else None


def strip_semantic_tag(term: str) -> str:
    """
    Strip semantic tag from FSN.

    Example: 'Myocardial infarction (disorder)' -> 'Myocardial infarction'
    """
    return re.sub(r"\s*\([^)]+\)$", "", term).strip()


def has_parentheses(term: str) -> bool:
    """Check if term contains parentheses."""
    return "(" in term or ")" in term


def extract_snomed_terms(
    rf2_root: str | Path,
    output_path: str | Path,
    semantic_tags: set[str] | None = None,
    active_only: bool = True,
    language: str = "en",
) -> pd.DataFrame:
    """
    Extract SNOMED-CT terms from RF2 release.

    Args:
        rf2_root: Path to RF2 release directory
        output_path: Path to output parquet file
        semantic_tags: Set of semantic tags to include (default: clinical concepts)
        active_only: Only include active descriptions
        language: Language code to filter by

    Returns:
        DataFrame with columns: concept_id, term, desc_type_id, semantic_tag
    """
    rf2_root = Path(rf2_root)
    output_path = Path(output_path)
    semantic_tags = semantic_tags or DEFAULT_SEMANTIC_TAGS

    print(f"RF2 root: {rf2_root}")
    print(f"Output path: {output_path}")

    if not rf2_root.exists():
        raise FileNotFoundError(f"RF2 root does not exist: {rf2_root}")

    # Find and load description file
    desc_path = find_description_file(rf2_root)
    print(f"Using Description file: {desc_path}")

    df = pd.read_csv(desc_path, sep="\t", dtype=str, keep_default_na=False)

    # Validate required columns
    for col in ("conceptId", "term"):
        if col not in df.columns:
            raise ValueError(f"Missing required column '{col}'")

    # Filter active descriptions
    if active_only and "active" in df.columns:
        before = len(df)
        df = df[df["active"] == "1"]
        print(f"Filtered active: {before:,} -> {len(df):,}")

    # Filter by language
    if language and "languageCode" in df.columns:
        before = len(df)
        df = df[df["languageCode"] == language]
        print(f"Filtered language={language}: {before:,} -> {len(df):,}")

    # Keep relevant columns
    keep_cols = ["conceptId", "term"]
    if "typeId" in df.columns:
        keep_cols.append("typeId")
    df = df[keep_cols].copy()

    # Rename columns
    df = df.rename(columns={"conceptId": "concept_id", "typeId": "desc_type_id"})
    df["term"] = df["term"].astype(str).str.strip()
    df = df[df["term"] != ""]

    # Extract semantic tag from FSN, propagate to synonyms
    df["semantic_tag"] = None
    is_fsn = df["desc_type_id"] == FSN_TYPE
    df.loc[is_fsn, "semantic_tag"] = df.loc[is_fsn, "term"].apply(extract_semantic_tag)

    # Propagate semantic tag to all descriptions of same concept
    df["semantic_tag"] = df.groupby("concept_id")["semantic_tag"].transform(
        lambda x: x.dropna().iloc[0] if not x.dropna().empty else None
    )
    df["semantic_tag"] = df["semantic_tag"].astype("string").str.strip().str.lower()

    # Filter by semantic tags
    before = len(df)
    df = df[df["semantic_tag"].isin(semantic_tags)]
    print(f"Filtered by semantic_tag: {before:,} -> {len(df):,}")

    # Strip semantic tag from FSN terms
    is_fsn = df["desc_type_id"] == FSN_TYPE
    df.loc[is_fsn, "term"] = df.loc[is_fsn, "term"].apply(strip_semantic_tag)

    # Remove synonyms with parentheses (noisy qualifiers)
    before = len(df)
    is_syn = df["desc_type_id"] == SYN_TYPE
    has_parens = df["term"].apply(has_parentheses)
    df = df[~(is_syn & has_parens)]
    print(f"Removed synonyms with parentheses: {before:,} -> {len(df):,}")

    # Remove bracketed terms
    before = len(df)
    df = df[~df["term"].str.startswith("[")]
    print(f"Removed terms starting with '[': {before:,} -> {len(df):,}")

    # Remove metadata concepts
    before = len(df)
    df = df[~df["concept_id"].str.startswith("900000000000")]
    print(f"Removed metadata concepts: {before:,} -> {len(df):,}")

    # Final cleanup
    df["term"] = df["term"].str.strip()
    df = df[df["term"] != ""]
    df = df.drop_duplicates(subset=["concept_id", "term"])

    print(f"Total rows (concept_id, term): {len(df):,}")

    if "desc_type_id" in df.columns:
        print(f"\nFSNs: {(df['desc_type_id'] == FSN_TYPE).sum():,}")
        print(f"Synonyms: {(df['desc_type_id'] == SYN_TYPE).sum():,}")

    print("\nSemantic tag counts:")
    print(df["semantic_tag"].value_counts().to_string())

    # Save output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    print(f"\nSaved to: {output_path}")

    return df


def main() -> None:
    """CLI entry point."""
    config = get_config()

    parser = argparse.ArgumentParser(
        description="Extract SNOMED-CT terms from RF2 release",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  extract-terms --rf2-root data/snomed/RF2_Release --output data/terms.parquet
  extract-terms --rf2-root /path/to/rf2 --output terms.parquet --language en

If --rf2-root or --output are not provided, values from config.yaml are used.
""",
    )
    parser.add_argument(
        "--rf2-root",
        default=config.data.rf2_root,
        help=f"Path to SNOMED RF2 release directory (default: {config.data.rf2_root})",
    )
    parser.add_argument(
        "--output",
        default=config.data.terms_parquet,
        help=f"Output parquet file path (default: {config.data.terms_parquet})",
    )
    parser.add_argument(
        "--language",
        default="en",
        help="Language code to filter by (default: en)",
    )
    parser.add_argument(
        "--include-inactive",
        action="store_true",
        help="Include inactive descriptions",
    )

    args = parser.parse_args()

    # Validate required paths
    if not args.rf2_root:
        print("Error: --rf2-root is required (or set data.rf2_root in config)")
        sys.exit(1)
    if not args.output:
        print("Error: --output is required (or set data.terms_parquet in config)")
        sys.exit(1)

    extract_snomed_terms(
        rf2_root=args.rf2_root,
        output_path=args.output,
        active_only=not args.include_inactive,
        language=args.language,
    )


if __name__ == "__main__":
    main()
