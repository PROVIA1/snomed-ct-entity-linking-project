#!/usr/bin/env python3
"""
Extract SNOMED terms from RF2 release files.

This script reads the SNOMED CT RF2 Description file and extracts
terms filtered by semantic type (procedures, findings, body structures, etc.)

Usage:
    python extract_snomed_terms.py
"""
from pathlib import Path
import sys

import pandas as pd
import re

# Add parent directory to path for config import
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import load_config, get_terms_parquet_path

# Load config (validates all required data)
config = load_config()

CONCEPT_TYPE_SUBSET = {
    "procedure",
    "body structure",
    "finding",
    "disorder",
    "morphologic abnormality",
    "regime/therapy",
    "cell structure",
}

# Paths from config
RF2_ROOT = Path(config["data"]["snomed_rf2_dir"])
OUT_PATH = get_terms_parquet_path(config)

LANG = "en"
ACTIVE_ONLY = True

# SNOMED description type IDs
FSN_TYPE = "900000000000003001"  # Fully Specified Name
SYN_TYPE = "900000000000013009"  # Synonym

def find_description_file(rf2_root: Path) -> Path:
    """Find RF2 Description file, preferring Snapshot > English."""
    desc_files = sorted(rf2_root.rglob("*_Description_*.txt"))
    if not desc_files:
        raise FileNotFoundError(f"No '*_Description_*.txt' file found under {rf2_root}")

    snapshot_files = [
        p for p in desc_files
        if ("snapshot" in p.name.lower())
        or any("snapshot" in part.lower() for part in p.parts)
    ]
    candidates = snapshot_files if snapshot_files else desc_files

    english = [
        p for p in candidates
        if "snapshot-en" in p.name.lower() or "_en_" in p.name.lower()
    ]
    return english[0] if english else candidates[0]


def find_concept_file(rf2_root: Path) -> Path:
    """Find RF2 Concept file, preferring Snapshot."""
    concept_files = sorted(rf2_root.rglob("*_Concept_*.txt"))
    if not concept_files:
        raise FileNotFoundError(f"No '*_Concept_*.txt' file found under {rf2_root}")

    snapshot_files = [
        p for p in concept_files
        if ("snapshot" in p.name.lower())
        or any("snapshot" in part.lower() for part in p.parts)
    ]
    return snapshot_files[0] if snapshot_files else concept_files[0]



def extract_semantic_tag(term: str) -> str | None:
    """'Myocardial infarction (disorder)' -> 'disorder'"""
    m = re.search(r"\(([^)]+)\)$", term)
    return m.group(1).strip() if m else None


def strip_semantic_tag(term: str) -> str:
    """'Myocardial infarction (disorder)' -> 'Myocardial infarction'"""
    return re.sub(r"\s*\([^)]+\)$", "", term).strip()


def has_parentheses(term: str) -> bool:
    return "(" in term or ")" in term



def main():
    print(f"RF2 root: {RF2_ROOT}")
    print(f"Output path: {OUT_PATH}")

    if not RF2_ROOT.exists():
        raise FileNotFoundError(f"RF2 root does not exist: {RF2_ROOT}")

    desc_path = find_description_file(RF2_ROOT)
    print(f"Using Description file:\n  {desc_path}")

    df = pd.read_csv(desc_path, sep="\t", dtype=str, keep_default_na=False)

    for col in ("conceptId", "term"):
        if col not in df.columns:
            raise ValueError(f"Missing required column '{col}'")

    if ACTIVE_ONLY and "active" in df.columns:
        df = df[df["active"] == "1"]

    # Filter to only active concepts (not just active descriptions)
    if ACTIVE_ONLY:
        concept_path = find_concept_file(RF2_ROOT)
        print(f"Using Concept file:\n  {concept_path}")
        concepts = pd.read_csv(concept_path, sep="\t", dtype=str, usecols=["id", "active"])
        active_concept_ids = set(concepts[concepts["active"] == "1"]["id"])
        before = len(df)
        df = df[df["conceptId"].isin(active_concept_ids)]
        print(f"Filtered to active concepts: {before:,} → {len(df):,}")

    if LANG and "languageCode" in df.columns:
        df = df[df["languageCode"] == LANG]

    keep_cols = ["conceptId", "term"]
    if "typeId" in df.columns:
        keep_cols.append("typeId")
    df = df[keep_cols].copy()

    df = df.rename(columns={"conceptId": "concept_id", "typeId": "desc_type_id"})
    df["term"] = df["term"].astype(str).str.strip()
    df = df[df["term"] != ""]

    # Extract semantic tag from FSN, propagate to synonyms
    df["semantic_tag"] = None
    is_fsn = df["desc_type_id"] == FSN_TYPE
    df.loc[is_fsn, "semantic_tag"] = df.loc[is_fsn, "term"].apply(extract_semantic_tag)

    df["semantic_tag"] = (
        df.groupby("concept_id")["semantic_tag"]
        .transform(lambda x: x.dropna().iloc[0] if not x.dropna().empty else None)
    )
    df["semantic_tag"] = df["semantic_tag"].astype("string").str.strip().str.lower()

    before = len(df)
    df = df[df["semantic_tag"].isin(CONCEPT_TYPE_SUBSET)]
    print(f"Filtered by semantic_tag: {before:,} → {len(df):,}")

    # Clean terms
    is_fsn = df["desc_type_id"] == FSN_TYPE
    df.loc[is_fsn, "term"] = df.loc[is_fsn, "term"].apply(strip_semantic_tag)

    # Remove synonyms with parentheses (noisy qualifiers)
    before = len(df)
    is_syn = df["desc_type_id"] == SYN_TYPE
    has_parens = df["term"].apply(has_parentheses)
    df = df[~(is_syn & has_parens)]
    print(f"Removed synonyms with parentheses: {before:,} → {len(df):,}")

    # Remove bracketed terms and metadata concepts
    before = len(df)
    df = df[~df["term"].str.startswith("[")]
    print(f"Removed terms starting with '[': {before:,} → {len(df):,}")

    before = len(df)
    df = df[~df["concept_id"].str.startswith("900000000000")]
    print(f"Removed metadata concepts: {before:,} → {len(df):,}")

    df["term"] = df["term"].str.strip()
    df = df[df["term"] != ""]


    df = df.drop_duplicates(subset=["concept_id", "term"])
    print(f"Total rows (concept_id, term): {len(df):,}")

    if "desc_type_id" in df.columns:
        print("\nDescription type counts:")
        print(df["desc_type_id"].value_counts())
        print(f"FSNs: {(df['desc_type_id'] == FSN_TYPE).sum():,}")
        print(f"Synonyms: {(df['desc_type_id'] == SYN_TYPE).sum():,}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    print("\nSemantic tag counts:")
    print(df["semantic_tag"].value_counts())

    df.to_parquet(OUT_PATH, index=False)
    print(f"\nSaved to: {OUT_PATH}")


if __name__ == "__main__":
    main()

# python research/scripts/concept_mapping/extract_terms.py
