#!/usr/bin/env python3
"""
KRISSBERT-based linker for SNOMED entity linking.

Links mention spans to SNOMED concepts using KRISSBERT embeddings with
entity markers (<ENT> mention </ENT>) and surrounding context.

Usage:
    python krissbert_linker.py \
        --input mentions.csv \
        --output linked.csv \
        --notes notes.csv \
        --topk 50 \
        --context-window 10
"""
from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
from typing import List, Optional, Dict, Any, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchAny, QueryRequest
from transformers import AutoModel, AutoTokenizer
from tqdm import tqdm


# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY")
COLLECTION = os.environ.get("QDRANT_COLLECTION", "snomed_krissbert")

MODEL_NAME = os.environ.get("KRISSBERT_MODEL", "microsoft/BiomedNLP-KRISSBERT-PubMed-UMLS-EL")
MAX_LEN = int(os.environ.get("MAX_LEN", "128"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "256"))
FETCH_LIMIT = int(os.environ.get("FETCH_LIMIT", "5000"))

ENT_START = "<ENT>"
ENT_END = "</ENT>"

DEFAULT_CONTEXT_WINDOW = 25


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
    Pack a mention without context (for dictionary-style lookups).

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
    batch_size: int = 32,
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

    Returns:
        np.ndarray of shape (len(triples), hidden_size)
    """
    all_vecs = []

    for i in tqdm(range(0, len(triples), batch_size), desc="Encoding"):
        batch_triples = triples[i:i + batch_size]

        packed = [pack_krissbert(tokenizer, l, m, r, max_len) for l, m, r in batch_triples]
        ids_list, attn_list = zip(*packed)

        # Convert to tensors
        input_ids = torch.tensor(ids_list, dtype=torch.long, device=device)
        attention_mask = torch.tensor(attn_list, dtype=torch.long, device=device)

        # Forward pass
        out = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=torch.zeros_like(input_ids),
        )

        # CLS pooling + normalization
        cls = out.last_hidden_state[:, 0, :]
        cls = F.normalize(cls, p=2, dim=1)

        all_vecs.append(cls.cpu().numpy().astype(np.float32))

    return np.vstack(all_vecs)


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
) -> List[Dict[str, Any]]:
    """Search for top synonyms and deduplicate by concept_id."""
    results = client.query_points(
        collection_name=collection,
        query=query_vector.tolist(),
        query_filter=query_filter,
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
) -> List[Dict[str, Any]]:
    """Plain search: no filtering."""
    return search_and_dedupe(client, collection, query_vector, topk, query_filter=None)


def search_filtered(
    client: QdrantClient,
    collection: str,
    query_vector: np.ndarray,
    semantic_types: List[str],
    topk: int,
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
    return search_and_dedupe(client, collection, query_vector, topk, query_filter=query_filter)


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


def dedupe_hits_to_concepts(hits, topk: int) -> List[Dict[str, Any]]:
    """Deduplicate hits by concept_id, keeping best score per concept."""
    concept_best: Dict[str, Dict[str, Any]] = {}

    for h in hits:
        p = getattr(h, "payload", None) or {}
        if not isinstance(p, dict):
            continue

        concept_id = p.get("concept_id")
        if not concept_id:
            continue

        score = float(getattr(h, "score", 0.0))

        if concept_id not in concept_best or score > concept_best[concept_id]["score"]:
            concept_best[concept_id] = {
                "concept_id": concept_id,
                "score": score,
                "semantic_tag": p.get("semantic_tag"),
                "matched_term": p.get("term"),
                "source": p.get("source"),
            }

    sorted_concepts = sorted(concept_best.values(), key=lambda x: x["score"], reverse=True)
    return sorted_concepts[:topk]


def search_batch(
    client: QdrantClient,
    collection: str,
    query_vectors: List[np.ndarray],
    topk: int,
    fetch_limit: int = FETCH_LIMIT,
) -> List[List[Dict[str, Any]]]:
    """Batch search Qdrant - much faster than individual queries."""
    requests = [
        QueryRequest(
            query=vec.tolist(),
            limit=fetch_limit,
            with_payload=True,
        )
        for vec in query_vectors
    ]

    results = client.query_batch_points(
        collection_name=collection,
        requests=requests,
    )

    all_candidates = []
    for res in results:
        hits = res.points if hasattr(res, "points") else res
        candidates = dedupe_hits_to_concepts(hits, topk)
        all_candidates.append(candidates)

    return all_candidates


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
) -> pd.DataFrame:
    """Link mentions to SNOMED concepts using KRISSBERT embeddings with context."""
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

    # Build query triples: (left_ctx, mention, right_ctx)
    query_triples: List[Tuple[str, str, str]] = []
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
                # Extract context and mention as separate components
                left_ctx, mention, right_ctx = extract_context_window(
                    text, start, end, context_window
                )

                # Optionally augment mention based on section
                if augment_by_section and section:
                    mention = augment_mention_by_section(mention, section)

                query_triples.append((left_ctx, mention, right_ctx))
                context_used.append(True)
            else:
                # No context available, use mention only
                query_triples.append(("", row["mention"], ""))
                context_used.append(False)
    else:
        # No notes or no context window - use mentions without context
        query_triples = [("", m, "") for m in df["mention"].tolist()]
        context_used = [False] * len(query_triples)
        sections = [None] * len(query_triples)
        noisy_mask = [False] * len(query_triples)

    df["context_used"] = context_used
    df["section"] = sections
    df["is_noisy_section"] = noisy_mask

    # Store query representation for debugging (optional)
    df["query_repr"] = [
        f"{l} {ENT_START} {m} {ENT_END} {r}".strip()
        for l, m, r in query_triples
    ]

    # Track stats
    noisy_count = sum(noisy_mask)
    if filter_noisy_sections and noisy_count > 0:
        print(f"Filtering out {noisy_count:,} mentions from noisy sections")

    has_types = type_col is not None and type_col in df.columns
    if mode == "filtered" and not has_types:
        print(f"Warning: Filtered mode requested but type column '{type_col}' not found.")

    print(f"Encoding {len(query_triples):,} queries...")
    embeddings = encode_triples_krissbert(
        tokenizer, model, query_triples, device, MAX_LEN, BATCH_SIZE
    )

    results = []
    skipped_noisy = 0
    context_count = sum(context_used)

    # Batch search Qdrant (much faster than individual queries)
    search_batch_size = 256  # Qdrant batch size
    print(f"Searching Qdrant in batches of {search_batch_size}...")

    all_candidates = []
    for batch_start in tqdm(range(0, len(embeddings), search_batch_size), desc="Batch search"):
        batch_end = min(batch_start + search_batch_size, len(embeddings))
        batch_vecs = [embeddings[i] for i in range(batch_start, batch_end)]
        batch_results = search_batch(client, collection, batch_vecs, topk)
        all_candidates.extend(batch_results)

    # Process results
    for i, (idx, row) in enumerate(df.iterrows()):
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

        candidates = all_candidates[i]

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
        result_row["candidate_semantic_tags"] = "|".join(str(t) for t in semantic_tags)
        result_row["filter_used"] = False
        result_row["filter_types"] = None
        result_row["skipped_noisy"] = False

        results.append(result_row)

    print(f"Context stats: {context_count:,}/{len(query_triples):,} queries used context")
    if filter_noisy_sections:
        print(f"Noisy section stats: {skipped_noisy:,} skipped")

    return pd.DataFrame(results)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="KRISSBERT-based SNOMED entity linker"
    )
    parser.add_argument("--input", "-i", required=True, help="Input CSV with mentions")
    parser.add_argument("--output", "-o", required=True, help="Output CSV with linked concepts")
    parser.add_argument("--notes", "-n", default=None,
                        help="CSV with clinical notes (columns: note_id, text)")
    parser.add_argument("--mode", "-m", choices=["plain", "filtered"], default="plain",
                        help="Search mode: plain or filtered")
    parser.add_argument("--topk", "-k", type=int, default=10, help="Number of candidates")
    parser.add_argument("--type-col", "-t", default="graph_type",
                        help="Type column name for filtered mode")
    parser.add_argument("--collection", "-c", default=COLLECTION,
                        help="Qdrant collection name")
    parser.add_argument("--context-window", "-w", type=int, default=DEFAULT_CONTEXT_WINDOW,
                        help="Context window size (words each side). 0=no context")
    parser.add_argument("--filter-noisy-sections", action="store_true",
                        help="Skip mentions from noisy sections (Name, Dates, etc.)")
    parser.add_argument("--augment-by-section", action="store_true",
                        help="Augment query mention based on section (experimental)")

    args = parser.parse_args()

    print("=" * 60)
    print("KRISSBERT LINKER")
    print("=" * 60)

    print(f"\nLoading {args.input}...")
    df = pd.read_csv(args.input)
    print(f"Loaded {len(df):,} rows")

    # Load notes (required for mention extraction)
    if not args.notes:
        raise ValueError("Notes file (--notes) is required for mention extraction")

    print(f"Loading notes from {args.notes}...")
    notes_df = pd.read_csv(args.notes, dtype={"note_id": str})
    print(f"Loaded {len(notes_df):,} notes")

    # Build note_id -> text lookup
    note_text_map = dict(zip(notes_df["note_id"].astype(str), notes_df["text"]))

    # Extract mentions from notes using start/end positions
    def extract_mention(row):
        note_id = str(row.get("note_id", ""))
        text = note_text_map.get(note_id, "")
        if not text:
            return None
        try:
            start = int(row.get("start", 0))
            end = int(row.get("end", 0))
        except (ValueError, TypeError):
            return None
        if start >= 0 and end > start and end <= len(text):
            return text[start:end].strip()
        return None

    df["mention"] = df.apply(extract_mention, axis=1)
    valid_mentions = df["mention"].notna().sum()
    print(f"Extracted {valid_mentions:,} mentions from notes")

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

    # Verify entity markers are in vocabulary (they should be for KRISSBERT)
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

    print(f"\nConnecting to Qdrant: {QDRANT_URL}")
    print(f"Collection: {args.collection}")
    client = connect_qdrant()

    try:
        info = client.get_collection(args.collection)
        print(f"Collection has {info.points_count:,} points")
    except Exception as e:
        raise RuntimeError(f"Collection '{args.collection}' not found: {e}")

    print(f"\nConfiguration:")
    print(f"  Linking mode: {args.mode}")
    print(f"  Top-k: {args.topk}")
    print(f"  Fetch limit: {FETCH_LIMIT}")
    print(f"  Max sequence length: {MAX_LEN}")
    print(f"  Context window: {args.context_window} words each side")
    print(f"  Filter noisy sections: {args.filter_noisy_sections}")
    print(f"  Augment by section: {args.augment_by_section}")
    print(f"  Packing: balanced left/right context")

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
