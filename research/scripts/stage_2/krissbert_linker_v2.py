#!/usr/bin/env python3
"""
KRISSBERT-based linker for SNOMED entity linking - VERSION 2.

Improvements over v1:
- Section extraction for queries
- Optional filtering of mentions from noisy sections
- Section-aware query augmentation (experimental)
- Section info logged for analysis
- Always uses context for queries (helps disambiguation)

Usage:
    python krissbert_linker_v2.py \
        --input mentions.csv \
        --output linked.csv \
        --notes notes.csv \
        --mode plain \
        --topk 50 \
        --context-window 10 \
        --filter-noisy-sections
"""
from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
from typing import List, Optional, Dict, Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchAny, MatchValue
from transformers import AutoModel, AutoTokenizer
from tqdm import tqdm


# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY")
COLLECTION = os.environ.get("QDRANT_COLLECTION", "snomed_krissbert_v2")

MODEL_NAME = os.environ.get("KRISSBERT_MODEL", "microsoft/BiomedNLP-KRISSBERT-PubMed-UMLS-EL")
MAX_LEN = int(os.environ.get("MAX_LEN", "128"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "32"))
FETCH_LIMIT = int(os.environ.get("FETCH_LIMIT", "5000"))

ENT_START = "<ENT>"
ENT_END = "</ENT>"

DEFAULT_CONTEXT_WINDOW = 10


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

NOISY_SECTIONS = {
    "Name:", "Unit No:", "Admission Date:", "Discharge Date:", "Date of Birth:",
    "Sex:", "Service:", "Attending:", "Medications on Admission:",
    "Discharge Medications:", "Followup Instructions:",
}

# NOTE: We previously tried using NO_CONTEXT_SECTIONS to match the indexer,
# but experiments showed that using context for queries actually helps
# disambiguation even in structured sections. Keeping context for all queries.


# ─────────────────────────────────────────────────────────────────────────────
# Type mapping
# ─────────────────────────────────────────────────────────────────────────────

TYPE_TO_PARENT = {
    "procedure": "procedure",
    "regime/therapy": "procedure",
    "Procedure": "procedure",
    "Regime/therapy": "procedure",
    "body structure": "body structure",
    "morphologic abnormality": "body structure",
    "cell structure": "body structure",
    "Body structure": "body structure",
    "Morphologic abnormality": "body structure",
    "Cell structure": "body structure",
    "finding": "finding",
    "disorder": "finding",
    "clinical finding": "finding",
    "Finding": "finding",
    "Disorder": "finding",
    "Clinical finding": "finding",
}

VALID_PARENT_TYPES = {"procedure", "body structure", "finding"}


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


def augment_mention_by_section(mention: str, section: Optional[str]) -> str:
    """Optionally augment mention based on section (experimental)."""
    # For now, keep as-is - augmentation is done at index time
    # This can be enabled for query-time augmentation experiments
    return mention


# ─────────────────────────────────────────────────────────────────────────────
# Context extraction
# ─────────────────────────────────────────────────────────────────────────────

def extract_context_window(
    text: str,
    start: int,
    end: int,
    window_words: int = 10,
) -> tuple[str, str, str]:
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


def build_krissbert_query(
    mention: str,
    left_context: str = "",
    right_context: str = "",
) -> str:
    """Build KRISSBERT-style query with entity markers."""
    parts = []
    if left_context:
        parts.append(left_context)
    parts.append(f"{ENT_START} {mention} {ENT_END}")
    if right_context:
        parts.append(right_context)

    return " ".join(parts)


# ─────────────────────────────────────────────────────────────────────────────
# Encoding
# ─────────────────────────────────────────────────────────────────────────────

def add_entity_markers_to_tokenizer(tokenizer):
    """Add <ENT> and </ENT> special tokens to tokenizer if not present."""
    special_tokens = [ENT_START, ENT_END]
    existing_tokens = set(tokenizer.get_vocab().keys())

    tokens_to_add = [t for t in special_tokens if t not in existing_tokens]

    if tokens_to_add:
        tokenizer.add_special_tokens({"additional_special_tokens": tokens_to_add})
        print(f"Added special tokens: {tokens_to_add}")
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


def encode_mentions(
    tokenizer, model, mentions: List[str], device: str, max_len: int, batch_size: int
) -> np.ndarray:
    """Encode all mentions in batches using CLS pooling."""
    all_embeddings = []
    for i in tqdm(range(0, len(mentions), batch_size), desc="Encoding mentions"):
        batch = mentions[i : i + batch_size]
        embs = encode_batch_cls_pooling(tokenizer, model, batch, device, max_len)
        all_embeddings.append(embs)
    return np.vstack(all_embeddings)


# ─────────────────────────────────────────────────────────────────────────────
# Qdrant operations
# ─────────────────────────────────────────────────────────────────────────────

def connect_qdrant() -> QdrantClient:
    if QDRANT_API_KEY:
        return QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=180)
    return QdrantClient(url=QDRANT_URL, timeout=180)


def search_and_dedupe(
    client: QdrantClient,
    collection: str,
    query_vector: np.ndarray,
    topk: int,
    query_filter: Optional[Filter] = None,
    exclude_train: bool = False,
) -> List[Dict[str, Any]]:
    """Search for top synonyms and deduplicate by concept_id."""
    # Build combined filter
    combined_filter = query_filter

    if exclude_train:
        exclude_condition = FieldCondition(
            key="source",
            match=MatchValue(value="train_prototype"),
        )
        if combined_filter is None:
            combined_filter = Filter(must_not=[exclude_condition])
        else:
            # Combine existing filter with exclude condition
            combined_filter = Filter(
                must=combined_filter.must or [],
                must_not=[exclude_condition] + (combined_filter.must_not or []),
            )

    results = client.query_points(
        collection_name=collection,
        query=query_vector.tolist(),
        query_filter=combined_filter,
        limit=FETCH_LIMIT,
        with_payload=True,
    )

    concept_best: Dict[str, Dict[str, Any]] = {}

    for r in results.points:
        concept_id = r.payload.get("concept_id")
        if concept_id is None:
            continue

        if concept_id not in concept_best or r.score > concept_best[concept_id]["score"]:
            concept_best[concept_id] = {
                "concept_id": concept_id,
                "score": r.score,
                "semantic_tag": r.payload.get("semantic_tag"),
                "matched_term": r.payload.get("term"),
                "source": r.payload.get("source"),
                "matched_section": r.payload.get("section"),
            }

    sorted_concepts = sorted(concept_best.values(), key=lambda x: x["score"], reverse=True)
    return sorted_concepts[:topk]


def search_plain(
    client: QdrantClient,
    collection: str,
    query_vector: np.ndarray,
    topk: int,
    exclude_train: bool = False,
) -> List[Dict[str, Any]]:
    """Plain search: no filtering."""
    return search_and_dedupe(client, collection, query_vector, topk, query_filter=None, exclude_train=exclude_train)


def search_filtered(
    client: QdrantClient,
    collection: str,
    query_vector: np.ndarray,
    semantic_types: List[str],
    topk: int,
    exclude_train: bool = False,
) -> List[Dict[str, Any]]:
    """Filtered search: only search within specified semantic types."""
    query_filter = Filter(
        must=[
            FieldCondition(
                key="semantic_tag",
                match=MatchAny(any=semantic_types),
            )
        ]
    )
    return search_and_dedupe(client, collection, query_vector, topk, query_filter=query_filter, exclude_train=exclude_train)


def get_parent_type(type_str: Optional[str]) -> Optional[str]:
    """Map a type string to its parent category."""
    if type_str is None:
        return None
    if isinstance(type_str, float):
        return None
    type_str = str(type_str).strip()
    if not type_str or type_str.lower() in {"nan", "none", "null", ""}:
        return None
    parent = TYPE_TO_PARENT.get(type_str)
    if parent:
        return parent
    parent = TYPE_TO_PARENT.get(type_str.lower())
    if parent:
        return parent
    type_lower = type_str.lower()
    for key, value in TYPE_TO_PARENT.items():
        if key.lower() in type_lower or type_lower in key.lower():
            return value
    return None


def get_filter_types_for_mention(mention_type: Optional[str]) -> Optional[List[str]]:
    """Get the list of semantic_tag values to filter on."""
    parent = get_parent_type(mention_type)
    if parent is None:
        return None
    if parent == "procedure":
        return ["procedure", "regime/therapy"]
    elif parent == "body structure":
        return ["body structure", "morphologic abnormality", "cell structure"]
    elif parent == "finding":
        return ["finding", "disorder"]
    else:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Main linking logic
# ─────────────────────────────────────────────────────────────────────────────

def link_mentions(
    df: pd.DataFrame,
    client: QdrantClient,
    tokenizer,
    model,
    device: str,
    mode: str,
    topk: int,
    type_col: Optional[str] = None,
    collection: str = COLLECTION,
    notes_df: Optional[pd.DataFrame] = None,
    context_window: int = 0,
    filter_noisy_sections: bool = False,
    augment_by_section: bool = False,
    exclude_train: bool = False,
) -> pd.DataFrame:
    """
    Link mentions to SNOMED concepts using KRISSBERT with entity markers.

    New in v2:
    - filter_noisy_sections: Skip mentions from admin/metadata sections
    - augment_by_section: Augment query mention based on section (experimental)
    - exclude_train: Exclude training prototypes from search (avoid data leakage)
    """
    df = df.copy()
    df["mention"] = df["mention"].fillna("").astype(str)

    # Pre-compute sections for all notes
    note_sections = {}
    note_texts = {}

    if notes_df is not None:
        print("Pre-computing sections for notes...")
        for _, row in tqdm(notes_df.iterrows(), total=len(notes_df), desc="Parsing sections"):
            note_id = str(row["note_id"])
            text = row["text"]
            note_texts[note_id] = text
            if text:
                note_sections[note_id] = extract_sections(text)
            else:
                note_sections[note_id] = {}

    # Build queries (with or without context)
    queries = []
    context_used = []
    sections = []
    noisy_mask = []

    if notes_df is not None and context_window > 0:
        for _, row in df.iterrows():
            note_id = str(row.get("note_id", ""))
            text = note_texts.get(note_id, "")
            section_dict = note_sections.get(note_id, {})

            try:
                start = int(row.get("start", 0))
                end = int(row.get("end", 0))
            except (ValueError, TypeError):
                start, end = 0, 0

            # Get section for this span
            section = get_section_for_span(section_dict, start, end) if text else None
            sections.append(section)
            noisy_mask.append(section in NOISY_SECTIONS if section else False)

            if text and start >= 0 and end > start and end <= len(text):
                mention = text[start:end]

                # Optionally augment mention based on section
                if augment_by_section and section:
                    mention = augment_mention_by_section(mention, section)

                # Always use context for queries (helps disambiguation)
                left_ctx, _, right_ctx = extract_context_window(
                    text, start, end, context_window
                )
                query = build_krissbert_query(mention, left_ctx, right_ctx)
                context_used.append(True)
            else:
                query = build_krissbert_query(row["mention"])
                context_used.append(False)

            queries.append(query)
    else:
        queries = [build_krissbert_query(m) for m in df["mention"].tolist()]
        context_used = [False] * len(queries)
        sections = [None] * len(queries)
        noisy_mask = [False] * len(queries)

    df["context_used"] = context_used
    df["query_text"] = queries
    df["section"] = sections
    df["is_noisy_section"] = noisy_mask

    # Track stats
    noisy_count = sum(noisy_mask)
    if filter_noisy_sections and noisy_count > 0:
        print(f"Filtering out {noisy_count:,} mentions from noisy sections")

    has_types = type_col is not None and type_col in df.columns
    if mode == "filtered" and not has_types:
        print(f"Warning: Filtered mode requested but type column '{type_col}' not found.")

    print(f"Encoding {len(queries):,} queries...")
    embeddings = encode_mentions(tokenizer, model, queries, device, MAX_LEN, BATCH_SIZE)

    results = []
    filtered_count = 0
    plain_count = 0
    skipped_noisy = 0
    context_count = sum(context_used)

    for i, (idx, row) in enumerate(tqdm(df.iterrows(), total=len(df), desc="Linking")):
        result_row = row.to_dict()

        # Skip noisy sections if requested
        if filter_noisy_sections and noisy_mask[i]:
            result_row["concept_id"] = None
            result_row["score"] = None
            result_row["matched_semantic_tag"] = None
            result_row["matched_term"] = None
            result_row["concept_candidates"] = ""
            result_row["candidate_scores"] = ""
            result_row["candidate_semantic_tags"] = ""
            result_row["filter_used"] = False
            result_row["filter_types"] = None
            result_row["skipped_noisy"] = True
            results.append(result_row)
            skipped_noisy += 1
            continue

        query_vec = embeddings[i]
        mention_type = row.get(type_col) if has_types else None

        use_filter = False
        filter_types = None

        if mode == "filtered" and mention_type is not None:
            filter_types = get_filter_types_for_mention(mention_type)
            if filter_types is not None:
                use_filter = True

        if use_filter:
            candidates = search_filtered(client, collection, query_vec, filter_types, topk, exclude_train=exclude_train)
            filtered_count += 1
        else:
            candidates = search_plain(client, collection, query_vec, topk, exclude_train=exclude_train)
            plain_count += 1

        concept_ids = [str(c["concept_id"]) for c in candidates]
        scores = [c["score"] for c in candidates]
        semantic_tags = [c["semantic_tag"] for c in candidates]
        matched_terms = [c["matched_term"] for c in candidates]

        if candidates:
            result_row["concept_id"] = concept_ids[0]
            result_row["score"] = scores[0]
            result_row["matched_semantic_tag"] = semantic_tags[0]
            result_row["matched_term"] = matched_terms[0]
            result_row["concept_candidates"] = "|".join(concept_ids)
        else:
            result_row["concept_id"] = None
            result_row["score"] = None
            result_row["matched_semantic_tag"] = None
            result_row["matched_term"] = None
            result_row["concept_candidates"] = ""

        result_row["candidate_scores"] = "|".join(f"{s:.6f}" for s in scores)
        result_row["candidate_semantic_tags"] = "|".join(semantic_tags)
        result_row["filter_used"] = use_filter
        result_row["filter_types"] = filter_types
        result_row["skipped_noisy"] = False

        results.append(result_row)

    print(f"\nSearch stats: {filtered_count:,} filtered, {plain_count:,} plain")
    print(f"Context stats: {context_count:,}/{len(queries):,} queries used context")
    if filter_noisy_sections:
        print(f"Noisy section stats: {skipped_noisy:,} skipped")

    return pd.DataFrame(results)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="KRISSBERT linker v2 with section filtering")
    parser.add_argument("--input", "-i", required=True, help="Input CSV with mentions")
    parser.add_argument("--output", "-o", required=True, help="Output CSV with linked concepts")
    parser.add_argument("--notes", "-n", default=None,
                        help="CSV with clinical notes (columns: note_id, text)")
    parser.add_argument("--mode", "-m", choices=["plain", "filtered"], default="plain",
                        help="Search mode: plain or filtered")
    parser.add_argument("--topk", "-k", type=int, default=10, help="Number of candidates")
    parser.add_argument("--type-col", "-t", default="graph_type",
                        help="Type column name for filtered mode")
    parser.add_argument("--mention-col", default="mention",
                        help="Mention column name")
    parser.add_argument("--collection", "-c", default=COLLECTION,
                        help="Qdrant collection name")
    parser.add_argument("--context-window", "-w", type=int, default=DEFAULT_CONTEXT_WINDOW,
                        help="Context window size (words each side). 0=no context")
    parser.add_argument("--filter-noisy-sections", action="store_true",
                        help="Skip mentions from noisy sections (Name, Dates, etc.)")
    parser.add_argument("--augment-by-section", action="store_true",
                        help="Augment query mention based on section (experimental)")
    parser.add_argument("--exclude-train", action="store_true",
                        help="Exclude training prototypes from search (avoid data leakage)")

    args = parser.parse_args()

    print(f"Loading {args.input}...")
    df = pd.read_csv(args.input)

    if args.mention_col != "mention" and args.mention_col in df.columns:
        df = df.rename(columns={args.mention_col: "mention"})

    if "mention" not in df.columns:
        raise ValueError(f"Mention column '{args.mention_col}' not found")

    print(f"Loaded {len(df):,} mentions")

    notes_df = None
    if args.notes:
        print(f"Loading notes from {args.notes}...")
        notes_df = pd.read_csv(args.notes, dtype={"note_id": str})
        print(f"Loaded {len(notes_df):,} notes")

    # Device selection: prefer CUDA, then MPS (Apple Silicon), then CPU
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"Device: {device}")
    print(f"Loading model: {MODEL_NAME}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(device).eval()

    tokens_added = add_entity_markers_to_tokenizer(tokenizer)
    if tokens_added:
        model.resize_token_embeddings(len(tokenizer))
        print(f"Resized model embeddings to {len(tokenizer)}")

    print(f"Connecting to Qdrant: {QDRANT_URL}")
    print(f"Collection: {args.collection}")
    client = connect_qdrant()

    try:
        info = client.get_collection(args.collection)
        print(f"Collection has {info.points_count:,} points")
    except Exception as e:
        raise RuntimeError(f"Collection '{args.collection}' not found: {e}")

    print(f"\nLinking mode: {args.mode}")
    print(f"Top-k: {args.topk}")
    print(f"Fetch limit: {FETCH_LIMIT}")
    print(f"Context window: {args.context_window} words each side")
    print(f"Filter noisy sections: {args.filter_noisy_sections}")
    print(f"Augment by section: {args.augment_by_section}")
    print(f"Exclude train prototypes: {args.exclude_train}")
    print(f"Entity markers: {ENT_START} ... {ENT_END}")

    result_df = link_mentions(
        df=df,
        client=client,
        tokenizer=tokenizer,
        model=model,
        device=device,
        mode=args.mode,
        topk=args.topk,
        type_col=args.type_col,
        collection=args.collection,
        notes_df=notes_df,
        context_window=args.context_window,
        filter_noisy_sections=args.filter_noisy_sections,
        augment_by_section=args.augment_by_section,
        exclude_train=args.exclude_train,
    )

    result_df.to_csv(args.output, index=False)
    print(f"\nSaved {len(result_df):,} linked mentions to {args.output}")

    # Stats
    if "score" in result_df.columns:
        valid_scores = result_df["score"].dropna()
        if len(valid_scores) > 0:
            print(f"\nScore statistics:")
            print(f"  Mean: {valid_scores.mean():.4f}")
            print(f"  Median: {valid_scores.median():.4f}")
            print(f"  Min: {valid_scores.min():.4f}")
            print(f"  Max: {valid_scores.max():.4f}")

    # Section breakdown
    if "section" in result_df.columns:
        section_counts = result_df["section"].value_counts(dropna=False)
        print(f"\nSection distribution (top 10):")
        for section, count in section_counts.head(10).items():
            print(f"  {section or 'None'}: {count:,}")

    if "skipped_noisy" in result_df.columns:
        skipped = result_df["skipped_noisy"].sum()
        if skipped > 0:
            print(f"\nSkipped {skipped:,} mentions from noisy sections")


if __name__ == "__main__":
    main()
