#!/usr/bin/env python3
"""
Index SNOMED terms into Qdrant using KRISSBERT embeddings.

Indexes multiple data sources:
- SNOMED terms from RF2 release
- Training mention prototypes with surrounding context
- OMOP/Athena synonyms
- Ontology-derived pseudo-sentences from SNOMED relationships

Usage:
    python index_qdrant_krissbert.py
"""
from __future__ import annotations

import hashlib
import os
import re
import sys
import time
from pathlib import Path
from typing import List, Optional, Set, Dict, Tuple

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

# Add parent directory to path for config import
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import load_config, get_rf2_paths, get_terms_parquet_path, get_physionet_paths, get_athena_paths, get_infrastructure_config

# ─────────────────────────────────────────────────────────────────────────────
# Load Configuration (validates all required data files)
# ─────────────────────────────────────────────────────────────────────────────

config = load_config()

# Infrastructure
infra = get_infrastructure_config(config)
QDRANT_URL = infra["qdrant_url"]
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY")
COLLECTION = os.environ.get("QDRANT_COLLECTION", "snomed_krissbert")

# Data paths from config
TERMS_PARQUET = get_terms_parquet_path(config)

physionet = get_physionet_paths(config)
TRAIN_ANN_PATH = physionet["train_annotations"]
TRAIN_NOTES_PATH = physionet["train_notes"]

athena = get_athena_paths(config)
ATHENA_CONCEPT_PATH = athena["concept_file"]
ATHENA_RELATIONSHIP_PATH = athena["relationship_file"]

# SNOMED RF2 paths (uses glob patterns to handle different release dates)
rf2_paths = get_rf2_paths(config)
SNOMED_REL_PATH = rf2_paths["relationship"]
SNOMED_DESC_PATH = rf2_paths["description"]
SNOMED_DEF_PATH = rf2_paths["text_definition"]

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
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "256"))
LOG_EVERY_BATCHES = int(os.environ.get("LOG_EVERY_BATCHES", "200"))

# Entity markers
ENT_START = "<ENT>"
ENT_END = "</ENT>"

# Context window for training prototypes (words on each side)
CONTEXT_WINDOW = int(os.environ.get("CONTEXT_WINDOW", "20"))


# ─────────────────────────────────────────────────────────────────────────────
# Section definitions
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


def extract_context_window(
    text: str,
    start: int,
    end: int,
    window_words: int = 10,
) -> Tuple[str, str, str]:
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


def stable_hash64_id(key: str) -> int:
    h = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, byteorder="big", signed=False)


def make_point_id(concept_id: str, term: str, source: str, index_key: Optional[str] = None) -> int:
    """Generate stable point ID."""
    if index_key:
        key = f"{source}|{concept_id}|{index_key}"
    else:
        key = f"{source}|{concept_id}|{term}"
    return stable_hash64_id(key)


# ─────────────────────────────────────────────────────────────────────────────
# KRISSBERT packing
# ─────────────────────────────────────────────────────────────────────────────

def pack_krissbert(
    tokenizer,
    left_ctx: str,
    mention: str,
    right_ctx: str,
    max_len: int,
) -> Tuple[List[int], List[int]]:
    """
    Pack input as [CLS] left_ctx <ENT> mention </ENT> right_ctx [SEP].

    Tokenizes each part separately, allocates context budget half-left/half-right,
    reallocates unused budget to the other side, and pads to max_len.
    """
    # Tokenize each part separately (no special tokens)
    left_ids = tokenizer.encode(left_ctx, add_special_tokens=False) if left_ctx else []
    mention_ids = tokenizer.encode(mention, add_special_tokens=False) if mention else []
    right_ids = tokenizer.encode(right_ctx, add_special_tokens=False) if right_ctx else []

    # Get marker token IDs
    ent_s = tokenizer.convert_tokens_to_ids(ENT_START)
    ent_e = tokenizer.convert_tokens_to_ids(ENT_END)

    # Build core: <ENT> mention </ENT>
    core = [ent_s] + mention_ids + [ent_e]

    # Reserve space for [CLS] and [SEP]
    max_ctx = max_len - len(core) - 2

    if max_ctx < 0:
        # Mention itself is too long; hard-truncate mention tokens but keep markers
        keep = max_len - 2 - 2  # space for markers + CLS/SEP
        core = [ent_s] + mention_ids[:max(0, keep)] + [ent_e]
        max_ctx = 0

    # Start with half/half budget
    left_budget = max_ctx // 2
    right_budget = max_ctx - left_budget

    # Reallocate unused budget from short side to long side
    left_actual = min(len(left_ids), left_budget)
    right_actual = min(len(right_ids), right_budget)

    left_unused = left_budget - left_actual
    right_unused = right_budget - right_actual

    # Give unused budget to the other side
    if left_unused > 0 and len(right_ids) > right_budget:
        # Left is short, give extra to right
        right_budget += left_unused
    if right_unused > 0 and len(left_ids) > left_budget:
        # Right is short, give extra to left
        left_budget += right_unused

    # Trim context (left: keep end, right: keep beginning)
    left_trim = left_ids[-left_budget:] if left_budget > 0 else []
    right_trim = right_ids[:right_budget] if right_budget > 0 else []

    # Assemble final sequence: [CLS] left_ctx <ENT> mention </ENT> right_ctx [SEP]
    ids = [tokenizer.cls_token_id] + left_trim + core + right_trim + [tokenizer.sep_token_id]
    attn = [1] * len(ids)

    # Pad to max_len
    pad_len = max_len - len(ids)
    if pad_len > 0:
        ids += [tokenizer.pad_token_id] * pad_len
        attn += [0] * pad_len

    # Sanity check: prevent silent bugs from length mismatches
    assert len(ids) == max_len and len(attn) == max_len, \
        f"Length mismatch: ids={len(ids)}, attn={len(attn)}, expected={max_len}"

    return ids, attn


def pack_krissbert_no_context(
    tokenizer,
    mention: str,
    max_len: int,
) -> Tuple[List[int], List[int]]:
    """
    Pack a mention without context (for dictionary-style entries).

    Format: [CLS] <ENT> mention </ENT> [SEP] [PAD]...
    """
    return pack_krissbert(tokenizer, "", mention, "", max_len)


# ─────────────────────────────────────────────────────────────────────────────
# Encoding
# ─────────────────────────────────────────────────────────────────────────────

@torch.inference_mode()
def encode_triples_krissbert(
    tokenizer,
    model,
    triples: List[Tuple[str, str, str]],
    device: str,
    max_len: int,
    batch_size: int = 256,
    show_progress: bool = False,
) -> np.ndarray:
    """
    Encode (left_ctx, mention, right_ctx) triples with entity markers.

    Args:
        tokenizer: HuggingFace tokenizer
        model: HuggingFace model
        triples: List of (left_context, mention, right_context) tuples
        device: 'cuda' or 'cpu'
        max_len: Maximum sequence length
        batch_size: Batch size for encoding
        show_progress: Whether to show progress bar

    Returns:
        np.ndarray of shape (len(triples), hidden_size)
    """
    all_vecs = []
    use_fp16 = device == "cuda"

    iterator = range(0, len(triples), batch_size)
    if show_progress:
        iterator = tqdm(iterator, desc="Encoding (KRISSBERT packing)")

    for i in iterator:
        batch_triples = triples[i:i + batch_size]

        packed = [pack_krissbert(tokenizer, l, m, r, max_len) for l, m, r in batch_triples]
        ids_list, attn_list = zip(*packed)

        # Convert to tensors
        input_ids = torch.tensor(ids_list, dtype=torch.long, device=device)
        attention_mask = torch.tensor(attn_list, dtype=torch.long, device=device)

        # Forward pass with optional fp16
        with torch.autocast(device_type="cuda", enabled=use_fp16):
            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=torch.zeros_like(input_ids),
            )

        # CLS pooling + normalization
        cls = out.last_hidden_state[:, 0, :].float()
        cls = F.normalize(cls, p=2, dim=1)

        all_vecs.append(cls.cpu().numpy().astype(np.float32))

    return np.vstack(all_vecs)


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
    # For SNOMED terms: no context
    df["left_ctx"] = ""
    df["right_ctx"] = ""

    print(f"Loaded {len(df):,} SNOMED terms")
    return df[["concept_id", "term", "semantic_tag", "source", "section", "left_ctx", "right_ctx"]]


def load_train_mentions_with_context(context_window: int = 20) -> pd.DataFrame:
    """Load training mentions with surrounding context for prototype indexing."""
    if not TRAIN_ANN_PATH.exists() or not TRAIN_NOTES_PATH.exists():
        print(f"Training files not found, skipping train mentions")
        return pd.DataFrame(columns=[
            "concept_id", "term", "left_ctx", "right_ctx", "semantic_tag", "source", "section"
        ])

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

            # Check if this is a NO_CONTEXT section
            if section in NO_CONTEXT_SECTIONS:
                # Use term only, no surrounding context
                return mention_clean, "", "", section
            else:
                # Extract context
                left_ctx, _, right_ctx = extract_context_window(txt, s, e, context_window)
                return mention_clean, left_ctx, right_ctx, section

        except Exception:
            return None, None, None, None

    print("Processing mentions with section filtering...")
    results = merged.apply(extract_mention_with_context_and_section, axis=1, result_type="expand")
    merged["term"] = results[0]
    merged["left_ctx"] = results[1]
    merged["right_ctx"] = results[2]
    merged["section"] = results[3]

    merged = merged[merged["term"].notna()].copy()

    # Filter out noisy sections
    total_before = len(merged)
    noisy_count = merged["section"].isin(NOISY_SECTIONS).sum()
    merged = merged[~merged["section"].isin(NOISY_SECTIONS)].copy()
    print(f"Filtered out {noisy_count:,} mentions from noisy sections ({total_before:,} -> {len(merged):,})")

    # Count NO_CONTEXT sections
    no_ctx_count = (merged["left_ctx"] == "").sum()
    print(f"Mentions without context (NO_CONTEXT sections): {no_ctx_count:,}")

    # Log section distribution
    section_counts = merged["section"].value_counts(dropna=False)
    print(f"Section distribution (top 10):\n{section_counts.head(10)}")

    # Deduplicate by concept_id + term + context
    merged["dedup_key"] = merged["concept_id"] + "|" + merged["term"] + "|" + merged["left_ctx"] + "|" + merged["right_ctx"]
    out = merged.drop_duplicates(subset=["dedup_key"]).copy()
    out = out.drop(columns=["dedup_key"])

    out["source"] = "train_prototype"
    out["semantic_tag"] = None

    print(f"Loaded {len(out):,} training prototypes (context window={context_window})")
    return out[["concept_id", "term", "left_ctx", "right_ctx", "semantic_tag", "source", "section"]]


def load_athena_synonyms(snomed_concept_ids: Set[str]) -> pd.DataFrame:
    """Load OMOP/Athena synonyms that map to SNOMED concepts."""
    if not ATHENA_CONCEPT_PATH.exists() or not ATHENA_RELATIONSHIP_PATH.exists():
        print(f"Athena files not found, skipping OMOP synonyms")
        return pd.DataFrame(columns=[
            "concept_id", "term", "left_ctx", "right_ctx", "semantic_tag", "source", "section"
        ])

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
    athena_syns["left_ctx"] = ""
    athena_syns["right_ctx"] = ""

    print(f"Loaded {len(athena_syns):,} Athena/OMOP synonyms")
    return athena_syns[["concept_id", "term", "left_ctx", "right_ctx", "semantic_tag", "source", "section"]]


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

    # Files are validated by config.load_config() at startup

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

    # Load TextDefinitions (optional file)
    text_defs = {}
    if SNOMED_DEF_PATH is not None and SNOMED_DEF_PATH.exists():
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
    """Generate pseudo-sentences from SNOMED relationships and definitions."""
    if rels is None or len(rels) == 0:
        return pd.DataFrame(columns=[
            "concept_id", "term", "left_ctx", "right_ctx", "semantic_tag", "source", "section"
        ])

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
            if concept_id in text_defs:
                pseudo_sentences.append({
                    "concept_id": concept_id,
                    "term": term,
                    "left_ctx": "Definition of",
                    "right_ctx": f": {text_defs[concept_id]}",
                    "semantic_tag": semantic_tag,
                    "source": source_name,
                    "section": None,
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

        concept_entries = []

        # Definition entry
        if concept_id in text_defs:
            concept_entries.append({
                "left_ctx": "Definition of",
                "right_ctx": f": {text_defs[concept_id]}",
            })

        # Parent (Is-a) entries
        for parent_term in parents[:3]:
            concept_entries.append({
                "left_ctx": "A",
                "right_ctx": f"{tag_part} is a type of {parent_term}.",
            })

        # Relationship entries
        for rel_name, values in rel_info.items():
            for value in values[:2]:
                concept_entries.append({
                    "left_ctx": "",
                    "right_ctx": f". {rel_name}: {value}.",
                })

        # Combined entry
        if parents and rel_info:
            parent_str = parents[0]
            key_rels = []
            for rel_name in ["Finding site", "Associated morphology", "Causative agent", "Method"]:
                if rel_name in rel_info:
                    key_rels.append(f"{rel_name.lower()}: {rel_info[rel_name][0]}")
            if key_rels:
                rel_str = ", ".join(key_rels[:3])
                concept_entries.append({
                    "left_ctx": "",
                    "right_ctx": f" is a {parent_str} with {rel_str}.",
                })

        for entry in concept_entries[:max_sentences_per_concept]:
            pseudo_sentences.append({
                "concept_id": concept_id,
                "term": term,
                "left_ctx": entry["left_ctx"],
                "right_ctx": entry["right_ctx"],
                "semantic_tag": semantic_tag,
                "source": source_name,
                "section": None,
            })

    out = pd.DataFrame(pseudo_sentences)
    if len(out) > 0:
        out["dedup_key"] = out["concept_id"] + "|" + out["term"] + "|" + out["left_ctx"] + "|" + out["right_ctx"]
        out = out.drop_duplicates(subset=["dedup_key"]).drop(columns=["dedup_key"])

    print(f"Generated {len(out):,} {source_name} pseudo-sentences")
    return out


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
        left_ctx = row.get("left_ctx", "") or ""
        right_ctx = row.get("right_ctx", "") or ""

        # Create unique key for point ID
        index_key = f"{left_ctx}|{term}|{right_ctx}"
        pid = make_point_id(concept_id, term, source, index_key)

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

        # Store context info for debugging
        if left_ctx:
            payload["left_ctx"] = left_ctx[:200]
        if right_ctx:
            payload["right_ctx"] = right_ctx[:200]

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
    print("KRISSBERT INDEXER")
    print("=" * 60)
    print(f"Context window for prototypes: {CONTEXT_WINDOW} words each side")
    print(f"Noisy sections filtered: {len(NOISY_SECTIONS)}")
    print(f"No-context sections: {NO_CONTEXT_SECTIONS}")
    print(f"Packing: balanced left/right context")

    # Load all data sources
    snomed_df = load_snomed_terms()

    # Load training mentions with context
    train_df = load_train_mentions_with_context(context_window=CONTEXT_WINDOW)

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

    # Generate ontology pseudo-sentences for OMOP synonyms
    omop_ontology_df = pd.DataFrame()
    if rels is not None and len(athena_df) > 0:
        print("\n--- Generating ontology context for OMOP synonyms ---")
        omop_ontology_df = generate_ontology_pseudosentences_for_terms(
            athena_df[["concept_id", "term"]].drop_duplicates(),
            rels, desc_lookup, text_defs, concept_id_to_tag,
            source_name="athena_omop_ontology",
            max_sentences_per_concept=5,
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

    # Deduplicate
    all_df["dedup_key"] = all_df["source"] + "|" + all_df["concept_id"] + "|" + all_df["term"] + "|" + all_df["left_ctx"].fillna("") + "|" + all_df["right_ctx"].fillna("")
    all_df = all_df.drop_duplicates(subset=["dedup_key"]).drop(columns=["dedup_key"])
    all_df = all_df.sort_values(["source", "concept_id", "term"]).reset_index(drop=True)

    total = len(all_df)
    print(f"\nTotal entries to index: {total:,}")
    print(f"  - SNOMED terms:         {len(snomed_df):,} (no context)")
    print(f"  - Train prototypes:     {len(train_df):,} (with context, section-filtered)")
    print(f"  - Athena synonyms:      {len(athena_df):,} (no context)")
    print(f"  - SNOMED ontology:      {len(snomed_ontology_df):,} (relationship-derived)")
    print(f"  - OMOP ontology:        {len(omop_ontology_df):,} (relationship-derived)")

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

    # Verify entity markers are in vocabulary
    ent_s_id = tokenizer.convert_tokens_to_ids(ENT_START)
    ent_e_id = tokenizer.convert_tokens_to_ids(ENT_END)

    if ent_s_id == tokenizer.unk_token_id or ent_e_id == tokenizer.unk_token_id:
        print(f"WARNING: Entity markers not in vocabulary!")
        print(f"  {ENT_START} -> {ent_s_id} (unk={tokenizer.unk_token_id})")
        print(f"  {ENT_END} -> {ent_e_id} (unk={tokenizer.unk_token_id})")
        print("  Adding special tokens...")
        tokenizer.add_special_tokens({"additional_special_tokens": [ENT_START, ENT_END]})
        model.resize_token_embeddings(len(tokenizer))
    else:
        print(f"Entity markers verified in vocabulary:")
        print(f"  {ENT_START} -> {ent_s_id}")
        print(f"  {ENT_END} -> {ent_e_id}")

    # Build triples for encoding
    print("\nBuilding (left_ctx, mention, right_ctx) triples...")
    triples = [
        (row["left_ctx"] or "", row["term"], row["right_ctx"] or "")
        for _, row in all_df.iterrows()
    ]

    # Probe for vector size
    probe_vecs = encode_triples_krissbert(
        tokenizer, model,
        [triples[0]],
        device, MAX_LEN, batch_size=1
    )
    vector_size = probe_vecs.shape[1]
    print(f"Vector size: {vector_size}")

    print(f"\nConnecting to Qdrant: {QDRANT_URL}")
    client = connect_qdrant()
    ensure_collection(client, vector_size)

    print(f"\nIndexing {total:,} entries...")
    start_time = time.time()

    # Larger upsert batch for Qdrant (accumulate multiple encode batches)
    UPSERT_BATCH_SIZE = BATCH_SIZE * 4  # 1024 points per upsert

    for offset in tqdm(range(0, total, UPSERT_BATCH_SIZE), desc="Indexing"):
        batch_df = all_df.iloc[offset:offset + UPSERT_BATCH_SIZE]
        batch_triples = triples[offset:offset + UPSERT_BATCH_SIZE]
        vectors = encode_triples_krissbert(
            tokenizer, model, batch_triples, device, MAX_LEN, batch_size=BATCH_SIZE
        )
        upsert_batch(client, vectors, batch_df)

    elapsed = time.time() - start_time
    print(f"\nDone! Indexed {total:,} entries in {elapsed/60:.1f} minutes")

    info = client.get_collection(COLLECTION)
    print(f"Collection '{COLLECTION}' has {info.points_count:,} points")


if __name__ == "__main__":
    main()
