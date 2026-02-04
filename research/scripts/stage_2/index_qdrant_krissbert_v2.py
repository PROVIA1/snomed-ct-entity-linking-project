#!/usr/bin/env python3
"""
Index SNOMED terms using KRISSBERT with entity markers - VERSION 2.

Improvements over v1:
- Noisy section filtering for training prototypes
- NO_CONTEXT_SECTIONS handling (no surrounding context for structured sections)
- Section info stored in payload
- OMOP ontology pseudo-sentences (relationship-derived context)
- Term augmentation: DISABLED for now

Indexes:
1. SNOMED terms (535K) - indexed as: <ENT> term </ENT>
2. Training mentions WITH CONTEXT (prototypes) - filtered by section
3. OMOP/Athena synonyms (740K) - indexed as: <ENT> term </ENT>
4. SNOMED ontology-derived pseudo-sentences - relationship-based context

Usage:
    python index_qdrant_krissbert_v2.py
"""
from __future__ import annotations

import hashlib
import os
import re
import time
from pathlib import Path
from typing import List, Optional, Set, Dict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    PointStruct,
    VectorParams,
    PayloadSchemaType,
)
from transformers import AutoModel, AutoTokenizer
from tqdm import tqdm


# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY")
COLLECTION = os.environ.get("QDRANT_COLLECTION", "snomed_krissbert_v2")

# Data paths
TERMS_PARQUET = Path("research/data/snomedgraph/terms.parquet")
TRAIN_ANN_PATH = Path(os.environ.get("TRAIN_ANN_PATH", "research/data/train_annotations_cleaned.csv"))
TRAIN_NOTES_PATH = Path(os.environ.get("TRAIN_NOTES_PATH", "research/data/mimic-iv_notes_training_set.csv"))

# SNOMED RF2 paths for ontology-derived pseudo-sentences
SNOMED_RF2_DIR = Path(os.environ.get(
    "SNOMED_RF2_DIR",
    "research/data/snomedgraph/SnomedCT_InternationalRF2_PRODUCTION_20251101T120000Z/Snapshot/Terminology"
))
SNOMED_REL_PATH = SNOMED_RF2_DIR / "sct2_Relationship_Snapshot_INT_20251101.txt"
SNOMED_DESC_PATH = SNOMED_RF2_DIR / "sct2_Description_Snapshot-en_INT_20251101.txt"
SNOMED_DEF_PATH = SNOMED_RF2_DIR / "sct2_TextDefinition_Snapshot-en_INT_20251101.txt"

# Athena/OMOP vocabulary
ATHENA_DIR = Path(os.environ.get("ATHENA_DIR", "research/data/athena"))
ATHENA_CONCEPT_PATH = ATHENA_DIR / "CONCEPT.csv"
ATHENA_RELATIONSHIP_PATH = ATHENA_DIR / "CONCEPT_RELATIONSHIP.csv"

# Relationship type IDs and their display names
RELATIONSHIP_TYPES = {
    "116680003": "Is a",
    "363698007": "Finding site",
    "116676008": "Associated morphology",
    "260686004": "Method",
    "363714003": "Interprets",
    "405813007": "Procedure site",
    "370135005": "Pathological process",
    "42752001": "Due to",
    "246075003": "Causative agent",
    "363700003": "Direct morphology",
    "405814001": "Procedure site indirect",
}

# Vocabularies to exclude
INVALID_VOCABS = (
    "SNOMED", "CAP", "CPT4", "MedDRA", "Gemscript",
    "ICD10CN", "ICD10GM", "ICD9ProcCN", "OPS",
)

# KRISSBERT model
MODEL_NAME = os.environ.get("KRISSBERT_MODEL", "microsoft/BiomedNLP-KRISSBERT-PubMed-UMLS-EL")
MAX_LEN = int(os.environ.get("MAX_LEN", "128"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "64"))
LOG_EVERY_BATCHES = int(os.environ.get("LOG_EVERY_BATCHES", "200"))

# Entity markers
ENT_START = "<ENT>"
ENT_END = "</ENT>"

# Context window for training prototypes (words on each side)
CONTEXT_WINDOW = int(os.environ.get("CONTEXT_WINDOW", "20"))


# ─────────────────────────────────────────────────────────────────────────────
# Section definitions (from index_qdrant_meanpool.py)
# ─────────────────────────────────────────────────────────────────────────────

SECTION_HEADINGS = [
    "Name:", "Unit No:", "Admission Date:", "Discharge Date:", "Date of Birth:",
    "Sex:", "Service:", "Allergies:", "Attending:", "Chief Complaint:",
    "History of Present Illness:", "Past Medical History:", "Social History:",
    "Family History:", "Physical Exam:", "Pathology:", "Brief Hospital Course:",
    "Medications on Admission:", "Discharge Medications:", "Discharge Disposition:",
    "Discharge Diagnosis:", "Discharge Condition:", "Discharge Instructions:",
    "Followup Instructions:", "Discharge:", "Pertinent Results:", "Studies:",
    "Major Surgical or Invasive Procedure:", "Review of systems:", "REVIEW OF SYSTEMS:",
    "ROS:", "Labs:", "Imaging:", "LABS:", "Vitals:", "Active Issues:",
    "Chronic Issues:", "Transitional Issues:", "FINAL DIAGNOSIS:", "Assessment and Plan:",
]

# Sections to skip (admin/metadata, not clinical content)
NOISY_SECTIONS = {
    "Name:", "Unit No:", "Admission Date:", "Discharge Date:", "Date of Birth:",
    "Sex:", "Service:", "Attending:", "Medications on Admission:",
    "Discharge Medications:", "Followup Instructions:",
}

# Sections where context doesn't help (structured lists) - use term only, no surrounding context
NO_CONTEXT_SECTIONS = {
    "Chief Complaint:",
    "Allergies:",
    "Major Surgical or Invasive Procedure:",
}


# ─────────────────────────────────────────────────────────────────────────────
# Section extraction
# ─────────────────────────────────────────────────────────────────────────────

def extract_sections(text: str) -> Dict[str, tuple]:
    """Extract section boundaries. Returns {section_name: (start, end)}."""
    if not text:
        return {}

    escaped_headings = [re.escape(h) for h in SECTION_HEADINGS]
    pattern = r"(" + "|".join(escaped_headings) + r")"

    sections = {}
    matches = list(re.finditer(pattern, text, re.IGNORECASE))

    for i, match in enumerate(matches):
        section_name = match.group(1)
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)

        # Normalize section name
        for heading in SECTION_HEADINGS:
            if heading.lower() == section_name.lower():
                section_name = heading
                break

        sections[section_name] = (start, end)

    return sections


def get_section_for_span(sections: Dict[str, tuple], start: int, end: int) -> Optional[str]:
    """Return section name containing the span, or None."""
    for section_name, (sec_start, sec_end) in sections.items():
        if start >= sec_start and end <= sec_end:
            return section_name
    return None


# NOTE: Term augmentation disabled for now - using raw mention text
# def augment_term_by_section(term: str, section: Optional[str]) -> str:
#     """Augment term based on section context to align with SNOMED FSN patterns."""
#     if section == "Allergies:":
#         return ("Allergy to " + term + " finding").lower().capitalize()
#     elif section == "Chief Complaint:":
#         return ("Disorder of " + term).lower().capitalize()
#     elif section == "Major Surgical or Invasive Procedure:":
#         return (term + " procedure").lower().capitalize()
#     elif len(term) <= 4 and term.isupper():
#         # Keep abbreviations as-is
#         return term
#     else:
#         return term.lower().capitalize()


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def norm_optional(x) -> Optional[str]:
    if x is None:
        return None
    try:
        if isinstance(x, float) and np.isnan(x):
            return None
    except Exception:
        pass
    s = str(x).strip()
    if s == "" or s.lower() in {"nan", "none", "null"}:
        return None
    return s


def clean_mention(text: str) -> Optional[str]:
    if text is None:
        return None
    s = str(text)
    s = re.sub(r"\s+", " ", s).strip()
    if not s or len(s) < 2 or len(s) > 200:
        return None
    return s


def wrap_with_markers(term: str) -> str:
    """Wrap a term with KRISSBERT entity markers."""
    return f"{ENT_START} {term} {ENT_END}"


def extract_context_window(
    text: str,
    start: int,
    end: int,
    window_words: int = 10,
) -> tuple:
    """Extract context window around a mention."""
    if not text or start < 0 or end > len(text):
        return "", "", ""

    mention = text[start:end]

    left_text = text[:start]
    left_words = left_text.split()
    left_context = " ".join(left_words[-window_words:]) if left_words else ""

    right_text = text[end:]
    right_words = right_text.split()
    right_context = " ".join(right_words[:window_words]) if right_words else ""

    return left_context, mention, right_context


def build_krissbert_text(
    mention: str,
    left_context: str = "",
    right_context: str = "",
) -> str:
    """Build KRISSBERT-style text with entity markers."""
    parts = []
    if left_context:
        parts.append(left_context)
    parts.append(f"{ENT_START} {mention} {ENT_END}")
    if right_context:
        parts.append(right_context)

    return " ".join(parts)


def stable_hash64_id(key: str) -> int:
    h = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, byteorder="big", signed=False)


def make_point_id(concept_id: str, term: str, source: str, index_text: Optional[str] = None) -> int:
    """Generate stable point ID."""
    if index_text:
        key = f"{source}|{concept_id}|{index_text}"
    else:
        key = f"{source}|{concept_id}|{term}"
    return stable_hash64_id(key)


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

def load_snomed_terms() -> pd.DataFrame:
    """Load SNOMED terms from parquet."""
    if not TERMS_PARQUET.exists():
        raise FileNotFoundError(f"Terms file not found: {TERMS_PARQUET}")

    df = pd.read_parquet(TERMS_PARQUET)
    df["concept_id"] = df["concept_id"].apply(norm_optional)
    df["term"] = df["term"].apply(norm_optional)
    df = df[(df["concept_id"].notna()) & (df["term"].notna())].copy()
    df["source"] = "snomed"
    df["section"] = None

    print(f"Loaded {len(df):,} SNOMED terms")
    return df[["concept_id", "term", "semantic_tag", "source", "section"]]


def load_train_mentions_with_context_v2(context_window: int = 10) -> pd.DataFrame:
    """
    Load training mentions WITH context (prototypes) - VERSION 2.

    Improvements:
    - Extracts section for each mention
    - Filters out mentions from noisy sections
    - Augments terms based on section context
    - Stores section info for payload

    Returns DataFrame with columns: concept_id, term, index_text, semantic_tag, source, section
    """
    if not TRAIN_ANN_PATH.exists() or not TRAIN_NOTES_PATH.exists():
        print(f"Training files not found, skipping train mentions")
        return pd.DataFrame(columns=["concept_id", "term", "index_text", "semantic_tag", "source", "section"])

    ann = pd.read_csv(TRAIN_ANN_PATH, dtype={"note_id": str, "concept_id": str})
    notes = pd.read_csv(TRAIN_NOTES_PATH, dtype={"note_id": str, "text": str})

    ann["concept_id"] = ann["concept_id"].apply(norm_optional)
    ann = ann[ann["concept_id"].notna()].copy()

    # Pre-compute sections for all notes
    print("Extracting sections from notes...")
    note_sections = {}
    note_texts = {}
    for _, row in tqdm(notes.iterrows(), total=len(notes), desc="Parsing sections"):
        note_id = row["note_id"]
        text = row["text"]
        note_texts[note_id] = text
        if text:
            note_sections[note_id] = extract_sections(text)
        else:
            note_sections[note_id] = {}

    merged = ann.merge(notes, on="note_id", how="left", validate="many_to_one")
    merged = merged[merged["text"].notna()].copy()

    def extract_mention_with_context_and_section(row):
        try:
            s, e = int(row["start"]), int(row["end"])
            txt = row["text"]
            note_id = row["note_id"]
            if s < 0 or e <= s or e > len(txt):
                return None, None, None, None

            # Get section
            sections = note_sections.get(note_id, {})
            section = get_section_for_span(sections, s, e)

            # Extract mention
            mention = txt[s:e]
            mention_clean = clean_mention(mention)
            if not mention_clean:
                return None, None, None, None

            # NOTE: Term augmentation disabled - using raw mention text
            # augmented_term = augment_term_by_section(mention_clean, section)
            term_to_index = mention_clean  # Use raw mention without augmentation

            # Check if this is a NO_CONTEXT section
            if section in NO_CONTEXT_SECTIONS:
                # Use term only, no surrounding context
                index_text = wrap_with_markers(term_to_index)
            else:
                # Extract context
                left_ctx, _, right_ctx = extract_context_window(txt, s, e, context_window)
                # Build KRISSBERT-style text with context
                index_text = build_krissbert_text(term_to_index, left_ctx, right_ctx)

            return mention_clean, term_to_index, index_text, section
        except Exception:
            return None, None, None, None

    print("Processing mentions with section filtering (augmentation disabled)...")
    results = merged.apply(extract_mention_with_context_and_section, axis=1, result_type="expand")
    merged["raw_term"] = results[0]
    merged["term"] = results[1]  # raw mention (augmentation disabled)
    merged["index_text"] = results[2]
    merged["section"] = results[3]

    merged = merged[merged["term"].notna() & merged["index_text"].notna()].copy()

    # Filter out noisy sections
    total_before = len(merged)
    noisy_count = merged["section"].isin(NOISY_SECTIONS).sum()
    merged = merged[~merged["section"].isin(NOISY_SECTIONS)].copy()
    print(f"Filtered out {noisy_count:,} mentions from noisy sections ({total_before:,} -> {len(merged):,})")

    # Count NO_CONTEXT sections
    no_ctx_count = merged["section"].isin(NO_CONTEXT_SECTIONS).sum()
    print(f"Mentions in NO_CONTEXT sections (term only, no surrounding context): {no_ctx_count:,}")

    # Log section distribution
    section_counts = merged["section"].value_counts(dropna=False)
    print(f"Section distribution (top 10):\n{section_counts.head(10)}")

    # Deduplicate
    out = merged[["concept_id", "term", "index_text", "section"]].drop_duplicates(subset=["concept_id", "index_text"])
    out["source"] = "train_prototype"
    out["semantic_tag"] = None

    print(f"Loaded {len(out):,} training prototypes (with context window={context_window}, section filtering)")
    return out[["concept_id", "term", "index_text", "semantic_tag", "source", "section"]]


def load_athena_synonyms(snomed_concept_ids: Set[str]) -> pd.DataFrame:
    """Load OMOP/Athena synonyms that map to SNOMED concepts."""
    if not ATHENA_CONCEPT_PATH.exists() or not ATHENA_RELATIONSHIP_PATH.exists():
        print(f"Athena files not found, skipping OMOP synonyms")
        return pd.DataFrame(columns=["concept_id", "term", "semantic_tag", "source", "section"])

    print(f"Loading Athena CONCEPT.csv...")
    concepts = pd.read_csv(
        ATHENA_CONCEPT_PATH,
        usecols=["concept_id", "concept_name", "vocabulary_id", "concept_code"],
        dtype={"concept_id": int, "concept_code": str},
        sep="\t",
    )

    print(f"Loading Athena CONCEPT_RELATIONSHIP.csv...")
    rels = pd.read_csv(
        ATHENA_RELATIONSHIP_PATH,
        usecols=["concept_id_1", "concept_id_2", "relationship_id"],
        dtype={"concept_id_1": int, "concept_id_2": int},
        sep="\t",
    )

    code_list = list(snomed_concept_ids)
    print(f"Filtering to {len(code_list):,} SNOMED codes...")

    athena_syns = (
        concepts.loc[
            (concepts.vocabulary_id == "SNOMED") & (concepts.concept_code.isin(code_list)),
            ["concept_id", "concept_code"],
        ]
        .merge(
            rels.loc[rels.relationship_id == "Maps to"],
            left_on="concept_id",
            right_on="concept_id_2",
        )
        .drop(columns=["concept_id", "concept_id_2", "relationship_id"])
        .merge(
            concepts.loc[
                ~concepts.vocabulary_id.isin(INVALID_VOCABS),
                ["concept_id", "concept_name"],
            ],
            left_on="concept_id_1",
            right_on="concept_id",
        )
        .drop(columns=["concept_id", "concept_id_1"])
        .drop_duplicates()
        .rename(columns={"concept_code": "concept_id", "concept_name": "term"})
    )

    athena_syns["concept_id"] = athena_syns.concept_id.astype(str)
    athena_syns["source"] = "athena_omop"
    athena_syns["semantic_tag"] = None
    athena_syns["section"] = None

    print(f"Loaded {len(athena_syns):,} Athena/OMOP synonyms")
    return athena_syns[["concept_id", "term", "semantic_tag", "source", "section"]]


def is_fsn_pattern(term: str) -> bool:
    """Check if term looks like an FSN."""
    SEMANTIC_TAGS = {
        "procedure", "body structure", "finding", "disorder",
        "morphologic abnormality", "regime/therapy", "cell structure",
    }
    match = re.search(r"\(([^)]+)\)\s*$", term)
    if match:
        tag = match.group(1).lower().strip()
        return tag in SEMANTIC_TAGS
    return False


def load_snomed_rf2_data():
    """
    Load SNOMED RF2 relationships, descriptions, and text definitions.
    Returns (rels_df, desc_lookup, text_defs) for reuse.
    """
    FSN_TYPE = "900000000000003001"
    SYN_TYPE = "900000000000013009"
    INFERRED_TYPE = "900000000000011006"

    if not SNOMED_REL_PATH.exists() or not SNOMED_DESC_PATH.exists():
        print(f"SNOMED RF2 files not found")
        return None, None, None

    print(f"Loading SNOMED RF2 relationships...")
    rels = pd.read_csv(
        SNOMED_REL_PATH,
        sep="\t",
        usecols=["sourceId", "destinationId", "typeId", "active", "characteristicTypeId"],
        dtype=str,
        keep_default_na=False,
    )
    rels = rels[rels["active"] == "1"].copy()
    rels = rels[rels["characteristicTypeId"] == INFERRED_TYPE].copy()
    rels = rels[rels["typeId"].isin(RELATIONSHIP_TYPES.keys())].copy()

    print(f"Loading SNOMED RF2 descriptions...")
    descs = pd.read_csv(
        SNOMED_DESC_PATH,
        sep="\t",
        usecols=["conceptId", "term", "typeId", "active"],
        dtype=str,
        keep_default_na=False,
    )
    descs = descs[descs["active"] == "1"].copy()
    descs = descs[descs["term"].str.strip() != ""].copy()
    descs = descs[descs["typeId"].isin([FSN_TYPE, SYN_TYPE])].copy()

    # Build term lookup
    desc_lookup = {}
    for _, row in descs[descs["typeId"] == FSN_TYPE].iterrows():
        cid = row["conceptId"]
        term = str(row["term"])
        term = re.sub(r"\s*\([^)]+\)$", "", term).strip()
        if term:
            desc_lookup[cid] = term

    for _, row in descs[descs["typeId"] == SYN_TYPE].iterrows():
        cid = row["conceptId"]
        term = str(row["term"]).strip()
        if is_fsn_pattern(term):
            continue
        if len(term) > 100:
            continue
        if term:
            desc_lookup[cid] = term

    # Load TextDefinitions
    text_defs = {}
    if SNOMED_DEF_PATH.exists():
        print(f"Loading SNOMED RF2 TextDefinitions...")
        defs = pd.read_csv(
            SNOMED_DEF_PATH,
            sep="\t",
            usecols=["conceptId", "term", "active"],
            dtype=str,
            keep_default_na=False,
        )
        defs = defs[defs["active"] == "1"].copy()
        defs = defs[defs["term"].str.strip() != ""].copy()
        for _, row in defs.iterrows():
            cid = row["conceptId"]
            if cid not in text_defs:
                definition = str(row["term"]).strip()
                if len(definition) > 300:
                    definition = definition[:297] + "..."
                text_defs[cid] = definition
        print(f"Loaded {len(text_defs):,} TextDefinitions")

    print(f"Loaded {len(rels):,} relationships of interest")
    return rels, desc_lookup, text_defs


def generate_ontology_pseudosentences_for_terms(
    terms_df: pd.DataFrame,
    rels: pd.DataFrame,
    desc_lookup: dict,
    text_defs: dict,
    concept_id_to_tag: dict,
    source_name: str = "snomed_ontology",
    max_sentences_per_concept: int = 10,
) -> pd.DataFrame:
    """
    Generate ontology-derived pseudo-sentences for a set of terms.
    Can be used for both SNOMED terms and OMOP synonyms.

    Args:
        terms_df: DataFrame with concept_id, term columns
        rels: Relationships DataFrame from load_snomed_rf2_data()
        desc_lookup: Term lookup dict from load_snomed_rf2_data()
        text_defs: Text definitions from load_snomed_rf2_data()
        concept_id_to_tag: Concept ID to semantic tag mapping
        source_name: Source identifier for generated entries
        max_sentences_per_concept: Max pseudo-sentences per concept-term pair
    """
    if rels is None or len(rels) == 0:
        return pd.DataFrame(columns=["concept_id", "term", "index_text", "semantic_tag", "source", "section"])

    rel_groups = rels.groupby("sourceId")
    pseudo_sentences = []

    # Get unique concept_id + term pairs
    term_pairs = terms_df[["concept_id", "term"]].drop_duplicates()

    for _, row in tqdm(term_pairs.iterrows(), total=len(term_pairs), desc=f"Generating {source_name}"):
        concept_id = row["concept_id"]
        term = row["term"]

        semantic_tag = concept_id_to_tag.get(concept_id)
        tag_part = f" ({semantic_tag})" if semantic_tag else ""

        if concept_id not in rel_groups.groups:
            # No relationships for this concept, create simple entry with definition if available
            if concept_id in text_defs:
                sentence = f"Definition of {ENT_START} {term} {ENT_END}: {text_defs[concept_id]}"
                pseudo_sentences.append({
                    "concept_id": concept_id, "term": term, "index_text": sentence,
                    "semantic_tag": semantic_tag, "source": source_name, "section": None,
                })
            continue

        group = rel_groups.get_group(concept_id)
        rel_info = {}
        parents = []

        for _, rel in group.iterrows():
            type_id = rel["typeId"]
            dest_id = rel["destinationId"]
            type_name = RELATIONSHIP_TYPES.get(type_id)
            dest_term = desc_lookup.get(dest_id)

            if not dest_term or not type_name:
                continue

            if type_id == "116680003":  # Is a
                if dest_term not in parents:
                    parents.append(dest_term)
            else:
                if type_name not in rel_info:
                    rel_info[type_name] = []
                if dest_term not in rel_info[type_name]:
                    rel_info[type_name].append(dest_term)

        concept_sentences = []

        if concept_id in text_defs:
            sentence = f"Definition of {ENT_START} {term} {ENT_END}: {text_defs[concept_id]}"
            concept_sentences.append(sentence)

        for parent_term in parents[:3]:
            sentence = f"A {ENT_START} {term} {ENT_END}{tag_part} is a type of {parent_term}."
            concept_sentences.append(sentence)

        for rel_name, values in rel_info.items():
            for value in values[:2]:
                sentence = f"{ENT_START} {term} {ENT_END}. {rel_name}: {value}."
                concept_sentences.append(sentence)

        if parents and rel_info:
            parent_str = parents[0]
            key_rels = []
            for rel_name in ["Finding site", "Associated morphology", "Causative agent", "Method"]:
                if rel_name in rel_info:
                    key_rels.append(f"{rel_name.lower()}: {rel_info[rel_name][0]}")
            if key_rels:
                rel_str = ", ".join(key_rels[:3])
                sentence = f"{ENT_START} {term} {ENT_END} is a {parent_str} with {rel_str}."
                concept_sentences.append(sentence)

        for sentence in concept_sentences[:max_sentences_per_concept]:
            pseudo_sentences.append({
                "concept_id": concept_id, "term": term, "index_text": sentence,
                "semantic_tag": semantic_tag, "source": source_name, "section": None,
            })

    out = pd.DataFrame(pseudo_sentences)
    if len(out) > 0:
        out = out.drop_duplicates(subset=["concept_id", "index_text"])

    print(f"Generated {len(out):,} {source_name} pseudo-sentences")
    return out


def load_snomed_ontology_pseudosentences(
    concept_id_to_term: dict,
    concept_id_to_tag: dict,
    max_sentences_per_concept: int = 10,
) -> pd.DataFrame:
    """Generate ontology-derived pseudo-sentences from SNOMED RF2 relationships."""
    if not SNOMED_REL_PATH.exists() or not SNOMED_DESC_PATH.exists():
        print(f"SNOMED RF2 files not found, skipping ontology pseudo-sentences")
        return pd.DataFrame(columns=["concept_id", "term", "index_text", "semantic_tag", "source", "section"])

    FSN_TYPE = "900000000000003001"
    SYN_TYPE = "900000000000013009"
    INFERRED_TYPE = "900000000000011006"

    print(f"Loading SNOMED RF2 relationships...")
    rels = pd.read_csv(
        SNOMED_REL_PATH,
        sep="\t",
        usecols=["sourceId", "destinationId", "typeId", "active", "characteristicTypeId"],
        dtype=str,
        keep_default_na=False,
    )
    rels = rels[rels["active"] == "1"].copy()
    rels = rels[rels["characteristicTypeId"] == INFERRED_TYPE].copy()

    print(f"Loading SNOMED RF2 descriptions...")
    descs = pd.read_csv(
        SNOMED_DESC_PATH,
        sep="\t",
        usecols=["conceptId", "term", "typeId", "active"],
        dtype=str,
        keep_default_na=False,
    )
    descs = descs[descs["active"] == "1"].copy()
    descs = descs[descs["term"].str.strip() != ""].copy()
    descs = descs[descs["typeId"].isin([FSN_TYPE, SYN_TYPE])].copy()

    # Load TextDefinitions
    text_defs = {}
    if SNOMED_DEF_PATH.exists():
        print(f"Loading SNOMED RF2 TextDefinitions...")
        defs = pd.read_csv(
            SNOMED_DEF_PATH,
            sep="\t",
            usecols=["conceptId", "term", "active"],
            dtype=str,
            keep_default_na=False,
        )
        defs = defs[defs["active"] == "1"].copy()
        defs = defs[defs["term"].str.strip() != ""].copy()
        for _, row in defs.iterrows():
            cid = row["conceptId"]
            if cid not in text_defs:
                definition = str(row["term"]).strip()
                if len(definition) > 300:
                    definition = definition[:297] + "..."
                text_defs[cid] = definition
        print(f"Loaded {len(text_defs):,} TextDefinitions")

    # Build term lookup
    desc_lookup = {}
    for _, row in descs[descs["typeId"] == FSN_TYPE].iterrows():
        cid = row["conceptId"]
        term = str(row["term"])
        term = re.sub(r"\s*\([^)]+\)$", "", term).strip()
        if term:
            desc_lookup[cid] = term

    for _, row in descs[descs["typeId"] == SYN_TYPE].iterrows():
        cid = row["conceptId"]
        term = str(row["term"]).strip()
        if is_fsn_pattern(term):
            continue
        if len(term) > 100:
            continue
        if term:
            desc_lookup[cid] = term

    for cid, term in concept_id_to_term.items():
        if cid not in desc_lookup:
            desc_lookup[cid] = term

    rels = rels[rels["typeId"].isin(RELATIONSHIP_TYPES.keys())].copy()
    print(f"Filtered to {len(rels):,} inferred relationships of interest")

    rel_groups = rels.groupby("sourceId")
    concepts_with_rels = set(rel_groups.groups.keys())

    pseudo_sentences = []

    for concept_id, group in rel_groups:
        if concept_id not in concept_id_to_term:
            continue

        term = desc_lookup.get(concept_id, concept_id_to_term[concept_id])
        semantic_tag = concept_id_to_tag.get(concept_id)

        rel_info = {}
        parents = []

        for _, rel in group.iterrows():
            type_id = rel["typeId"]
            dest_id = rel["destinationId"]
            type_name = RELATIONSHIP_TYPES.get(type_id)
            dest_term = desc_lookup.get(dest_id)

            if not dest_term or not type_name:
                continue

            if type_id == "116680003":
                if dest_term not in parents:
                    parents.append(dest_term)
            else:
                if type_name not in rel_info:
                    rel_info[type_name] = []
                if dest_term not in rel_info[type_name]:
                    rel_info[type_name].append(dest_term)

        concept_sentences = []
        tag_part = f" ({semantic_tag})" if semantic_tag else ""

        if concept_id in text_defs:
            sentence = f"Definition of {ENT_START} {term} {ENT_END}: {text_defs[concept_id]}"
            concept_sentences.append(sentence)

        for parent_term in parents[:3]:
            sentence = f"A {ENT_START} {term} {ENT_END}{tag_part} is a type of {parent_term}."
            concept_sentences.append(sentence)

        for rel_name, values in rel_info.items():
            for value in values[:2]:
                sentence = f"{ENT_START} {term} {ENT_END}. {rel_name}: {value}."
                concept_sentences.append(sentence)

        if parents and rel_info:
            parent_str = parents[0]
            key_rels = []
            for rel_name in ["Finding site", "Associated morphology", "Causative agent", "Method"]:
                if rel_name in rel_info:
                    key_rels.append(f"{rel_name.lower()}: {rel_info[rel_name][0]}")

            if key_rels:
                rel_str = ", ".join(key_rels[:3])
                sentence = f"{ENT_START} {term} {ENT_END} is a {parent_str} with {rel_str}."
                concept_sentences.append(sentence)

        for sentence in concept_sentences[:max_sentences_per_concept]:
            pseudo_sentences.append({
                "concept_id": concept_id,
                "term": term,
                "index_text": sentence,
                "semantic_tag": semantic_tag,
                "source": "snomed_ontology",
                "section": None,
            })

    concepts_without_rels = set(concept_id_to_term.keys()) - concepts_with_rels
    fallback_count = 0
    for concept_id in concepts_without_rels:
        term = desc_lookup.get(concept_id, concept_id_to_term[concept_id])
        semantic_tag = concept_id_to_tag.get(concept_id)
        tag_part = f" ({semantic_tag})" if semantic_tag else ""

        if concept_id in text_defs:
            sentence = f"Definition of {ENT_START} {term} {ENT_END}: {text_defs[concept_id]}"
            pseudo_sentences.append({
                "concept_id": concept_id,
                "term": term,
                "index_text": sentence,
                "semantic_tag": semantic_tag,
                "source": "snomed_ontology",
                "section": None,
            })
            fallback_count += 1
        else:
            sentence = f"Concept {ENT_START} {term} {ENT_END}{tag_part}."
            pseudo_sentences.append({
                "concept_id": concept_id,
                "term": term,
                "index_text": sentence,
                "semantic_tag": semantic_tag,
                "source": "snomed_ontology",
                "section": None,
            })
            fallback_count += 1

    out = pd.DataFrame(pseudo_sentences)
    if len(out) > 0:
        out = out.drop_duplicates(subset=["concept_id", "index_text"])

    print(f"Generated {len(out):,} ontology pseudo-sentences (max {max_sentences_per_concept}/concept, {fallback_count:,} fallbacks)")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Encoding
# ─────────────────────────────────────────────────────────────────────────────

def add_entity_markers_to_tokenizer(tokenizer):
    """Add <ENT> and </ENT> special tokens if not present."""
    special_tokens = [ENT_START, ENT_END]
    existing = set(tokenizer.get_vocab().keys())
    to_add = [t for t in special_tokens if t not in existing]

    if to_add:
        tokenizer.add_special_tokens({"additional_special_tokens": to_add})
        print(f"Added special tokens: {to_add}")
        return True
    return False


@torch.inference_mode()
def encode_batch_cls_pooling(
    tokenizer, model, texts: List[str], device: str, max_len: int
) -> np.ndarray:
    """Encode texts using CLS token pooling."""
    batch = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    ).to(device)

    out = model(**batch)
    cls_embeddings = out.last_hidden_state[:, 0, :]
    emb = F.normalize(cls_embeddings, p=2, dim=1)
    return emb.cpu().numpy().astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Qdrant
# ─────────────────────────────────────────────────────────────────────────────

def connect_qdrant() -> QdrantClient:
    if QDRANT_API_KEY:
        return QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=300)
    return QdrantClient(url=QDRANT_URL, timeout=300)


def ensure_collection(client: QdrantClient, vector_size: int):
    """Create collection if not exists."""
    try:
        existing = client.get_collection(COLLECTION)
        print(f"Collection '{COLLECTION}' exists with {existing.points_count:,} points")
        return
    except Exception:
        pass

    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
    )
    print(f"Created collection: {COLLECTION}")

    # Create payload indexes (including section)
    for field in ("concept_id", "semantic_tag", "source", "section"):
        try:
            client.create_payload_index(
                collection_name=COLLECTION,
                field_name=field,
                field_schema=PayloadSchemaType.KEYWORD,
            )
        except Exception:
            pass


def upsert_batch(
    client: QdrantClient,
    vectors: np.ndarray,
    batch_df: pd.DataFrame,
) -> int:
    """Upsert a batch of points."""
    points = []

    for vec, (_, row) in zip(vectors, batch_df.iterrows()):
        concept_id = norm_optional(row["concept_id"])
        term = norm_optional(row["term"])
        if concept_id is None or term is None:
            continue

        source = norm_optional(row.get("source")) or "snomed"
        index_text = norm_optional(row.get("index_text"))

        pid = make_point_id(concept_id, term, source, index_text)

        payload = {
            "concept_id": concept_id,
            "term": term,
            "source": source,
        }

        semantic_tag = norm_optional(row.get("semantic_tag"))
        if semantic_tag:
            payload["semantic_tag"] = semantic_tag

        section = norm_optional(row.get("section"))
        if section:
            payload["section"] = section

        if index_text:
            payload["index_text"] = index_text[:500] if len(index_text) > 500 else index_text

        points.append(PointStruct(id=pid, vector=vec.tolist(), payload=payload))

    if points:
        client.upsert(collection_name=COLLECTION, points=points)
    return len(points)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    print("=" * 60)
    print("KRISSBERT INDEXER V2 (with OMOP ontology context)")
    print("=" * 60)
    print(f"Context window for prototypes: {CONTEXT_WINDOW} words each side")
    print(f"Noisy sections filtered: {len(NOISY_SECTIONS)}")
    print(f"No-context sections: {NO_CONTEXT_SECTIONS}")

    # Load all data sources
    snomed_df = load_snomed_terms()
    snomed_df["index_text"] = snomed_df["term"].apply(wrap_with_markers)

    # Load training mentions WITH context and section filtering (augmentation disabled)
    train_df = load_train_mentions_with_context_v2(context_window=CONTEXT_WINDOW)

    # Get concept tags from SNOMED for merging
    concept_tags = (
        snomed_df[["concept_id", "semantic_tag"]]
        .dropna(subset=["semantic_tag"])
        .drop_duplicates(subset=["concept_id"])
    )

    if len(train_df) > 0:
        train_df = train_df.drop(columns=["semantic_tag"]).merge(
            concept_tags, on="concept_id", how="left"
        )

    # Load Athena synonyms
    snomed_ids = set(snomed_df["concept_id"].unique())
    athena_df = load_athena_synonyms(snomed_ids)
    if len(athena_df) > 0:
        athena_df = athena_df.drop(columns=["semantic_tag"]).merge(
            concept_tags, on="concept_id", how="left"
        )
        athena_df["index_text"] = athena_df["term"].apply(wrap_with_markers)

    # Load SNOMED RF2 data once for reuse
    rels, desc_lookup, text_defs = load_snomed_rf2_data()

    # Get preferred terms for SNOMED
    SYN_TYPE = "900000000000013009"
    snomed_with_type = pd.read_parquet(TERMS_PARQUET)
    snomed_with_type["concept_id"] = snomed_with_type["concept_id"].apply(norm_optional)
    snomed_with_type["term"] = snomed_with_type["term"].apply(norm_optional)
    snomed_with_type = snomed_with_type[(snomed_with_type["concept_id"].notna()) & (snomed_with_type["term"].notna())].copy()

    snomed_with_type["is_synonym"] = snomed_with_type["desc_type_id"] == SYN_TYPE
    snomed_with_type = snomed_with_type.sort_values(["concept_id", "is_synonym"], ascending=[True, False])
    preferred_terms = snomed_with_type.groupby("concept_id").first().reset_index()

    concept_id_to_term = dict(zip(preferred_terms["concept_id"], preferred_terms["term"]))
    concept_id_to_tag = dict(zip(
        concept_tags["concept_id"],
        concept_tags["semantic_tag"]
    ))

    # Update desc_lookup with preferred terms
    if desc_lookup:
        for cid, term in concept_id_to_term.items():
            if cid not in desc_lookup:
                desc_lookup[cid] = term

    # Generate ontology pseudo-sentences for SNOMED terms
    snomed_ontology_df = pd.DataFrame()
    if rels is not None:
        snomed_terms_for_ontology = snomed_df[["concept_id", "term"]].drop_duplicates()
        snomed_ontology_df = generate_ontology_pseudosentences_for_terms(
            snomed_terms_for_ontology,
            rels, desc_lookup, text_defs, concept_id_to_tag,
            source_name="snomed_ontology",
            max_sentences_per_concept=10,
        )

    # Generate ontology pseudo-sentences for OMOP synonyms (NEW!)
    omop_ontology_df = pd.DataFrame()
    if rels is not None and len(athena_df) > 0:
        print("\n--- Generating ontology context for OMOP synonyms ---")
        omop_ontology_df = generate_ontology_pseudosentences_for_terms(
            athena_df[["concept_id", "term"]].drop_duplicates(),
            rels, desc_lookup, text_defs, concept_id_to_tag,
            source_name="athena_omop_ontology",
            max_sentences_per_concept=5,  # Fewer per term since there are many synonyms
        )

    # Combine all sources
    all_dfs = [snomed_df, train_df]
    if len(athena_df) > 0:
        all_dfs.append(athena_df)
    if len(snomed_ontology_df) > 0:
        all_dfs.append(snomed_ontology_df)
    if len(omop_ontology_df) > 0:
        all_dfs.append(omop_ontology_df)

    all_df = pd.concat(all_dfs, ignore_index=True)
    all_df = all_df.drop_duplicates(subset=["source", "concept_id", "index_text"])
    all_df = all_df.sort_values(["source", "concept_id", "term"]).reset_index(drop=True)

    total = len(all_df)
    print(f"\nTotal entries to index: {total:,}")
    print(f"  - SNOMED terms:         {len(snomed_df):,} (simple wrapped)")
    print(f"  - Train prototypes:     {len(train_df):,} (with context, section-filtered)")
    print(f"  - Athena synonyms:      {len(athena_df):,} (simple wrapped)")
    print(f"  - SNOMED ontology:      {len(snomed_ontology_df):,} (relationship-derived)")
    print(f"  - OMOP ontology:        {len(omop_ontology_df):,} (relationship-derived, NEW!)")

    # Load model
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"\nDevice: {device}")
    print(f"Loading model: {MODEL_NAME}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(device).eval()

    if add_entity_markers_to_tokenizer(tokenizer):
        model.resize_token_embeddings(len(tokenizer))
        print(f"Resized embeddings to {len(tokenizer)}")

    probe = encode_batch_cls_pooling(
        tokenizer, model,
        [all_df["index_text"].iloc[0]],
        device, MAX_LEN
    )
    vector_size = probe.shape[1]
    print(f"Vector size: {vector_size}")

    print(f"\nConnecting to Qdrant: {QDRANT_URL}")
    client = connect_qdrant()
    ensure_collection(client, vector_size)

    print(f"\nIndexing {total:,} entries...")
    start_time = time.time()

    for offset in tqdm(range(0, total, BATCH_SIZE), desc="Indexing"):
        batch_df = all_df.iloc[offset:offset + BATCH_SIZE]
        texts_to_encode = batch_df["index_text"].tolist()
        vectors = encode_batch_cls_pooling(tokenizer, model, texts_to_encode, device, MAX_LEN)
        upsert_batch(client, vectors, batch_df)

    elapsed = time.time() - start_time
    print(f"\nDone! Indexed {total:,} entries in {elapsed/60:.1f} minutes")

    info = client.get_collection(COLLECTION)
    print(f"Collection '{COLLECTION}' has {info.points_count:,} points")


if __name__ == "__main__":
    main()
