#!/usr/bin/env python3
"""
Entity linker supporting both hybrid (dense + sparse) and dense-only Qdrant collections.

Automatically detects collection type from metadata and adjusts query strategy:
- Hybrid: Uses RRF fusion of dense embeddings + BM25 sparse vectors
- Dense-only: Uses pure semantic search with dense embeddings only
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import List, Dict, Optional, Any, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel
from qdrant_client import QdrantClient
from qdrant_client.models import SparseVector, QueryRequest, Query, Prefetch, SearchRequest, Filter, FieldCondition, MatchAny

# Clinical note section headers for MIMIC (same as indexing)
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


def extract_sections(text: str) -> dict:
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

        # Normalize to canonical form
        for heading in SECTION_HEADINGS:
            if heading.lower() == section_name.lower():
                section_name = heading
                break

        sections[section_name] = (start, end)

    return sections


def get_section_for_span(sections: dict, start: int, end: int) -> Optional[str]:
    """Return section name containing the span, or None."""
    for section_name, (sec_start, sec_end) in sections.items():
        if start >= sec_start and end <= sec_end:
            return section_name
    return None


def augment_term_by_section(term: str, section: Optional[str]) -> str:
    """Augment term based on section context (same as indexing)."""
    if section == "Allergies:":
        return ("Allergy to " + term + " finding").lower().capitalize()
    elif section == "Chief Complaint:":
        return ("Disorder of " + term).lower().capitalize()
    elif section == "Major Surgical or Invasive Procedure:":
        return (term + " procedure").lower().capitalize()
    elif len(term) <= 4 and term.isupper():
        return term  # Keep acronyms
    else:
        return term.lower().capitalize()


def clean_mention(text: str) -> Optional[str]:
    if text is None:
        return None
    s = str(text)
    s = re.sub(r"\s+", " ", s).strip()
    if not s:
        return None
    return s


# Semantic tag families for flexible matching
TAG_FAMILIES = {
    "finding": ["finding", "disorder"],
    "disorder": ["finding", "disorder"],
    "body structure": ["body structure", "morphologic abnormality", "cell structure"],
    "morphologic abnormality": ["body structure", "morphologic abnormality"],
    "cell structure": ["body structure", "cell structure"],
    "procedure": ["procedure", "regime/therapy"],
    "regime/therapy": ["procedure", "regime/therapy"],
}


def build_semantic_tag_filter(entity_type: str) -> Optional[Filter]:
    """Build Qdrant filter for semantic tag matching."""
    if not entity_type or not entity_type.strip():
        return None

    et = entity_type.strip().lower()

    # Expand to tag family
    tags_to_match = TAG_FAMILIES.get(et, [et])

    return Filter(
        must=[
            FieldCondition(
                key="semantic_tag",
                match=MatchAny(any=tags_to_match),
            )
        ]
    )


class BM25SparseEncoder:
    """Simple BM25-style sparse encoder using character n-grams."""
    
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.vocab = {}
        self.idf = {}
        self.avgdl = 0.0
        self.num_docs = 0
        
    def _tokenize(self, text: str):
        """Tokenize into character 3-grams for subword matching."""
        text = text.lower()
        tokens = []
        words = re.findall(r'\b\w+\b', text)
        tokens.extend(words)
        for word in words:
            if len(word) >= 3:
                for i in range(len(word) - 2):
                    tokens.append(word[i:i+3])
        return tokens
    
    def fit(self, texts):
        """Build vocabulary and compute IDF from corpus."""
        doc_freqs = defaultdict(int)
        total_len = 0
        
        for text in texts:
            tokens = self._tokenize(text)
            total_len += len(tokens)
            unique_tokens = set(tokens)
            for token in unique_tokens:
                doc_freqs[token] += 1
        
        self.num_docs = len(texts)
        self.avgdl = total_len / max(self.num_docs, 1)
        
        for idx, (token, df) in enumerate(sorted(doc_freqs.items())):
            self.vocab[token] = idx
            self.idf[token] = np.log((self.num_docs - df + 0.5) / (df + 0.5) + 1.0)
        
        print(f"BM25 vocab size: {len(self.vocab):,}")
        
    def encode(self, text: str) -> SparseVector:
        """Encode text to sparse vector."""
        tokens = self._tokenize(text)
        term_freqs = Counter(tokens)
        doc_len = len(tokens)
        
        indices = []
        values = []
        
        for token, tf in term_freqs.items():
            if token not in self.vocab:
                continue
            
            idx = self.vocab[token]
            idf = self.idf.get(token, 0.0)
            
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (1 - self.b + self.b * (doc_len / self.avgdl))
            score = idf * (numerator / denominator)
            
            if score > 0:
                indices.append(idx)
                values.append(score)
        
        return SparseVector(indices=indices, values=values)

def connect_qdrant(url: str, api_key: Optional[str]) -> QdrantClient:
    if api_key:
        return QdrantClient(url=url, api_key=api_key, timeout=180)
    return QdrantClient(url=url, timeout=180)

@torch.inference_mode()
def embed_batch(tok, mdl, texts: List[str], device: str, max_len: int, pooling: str = "cls") -> np.ndarray:
    """
    Embed a batch of texts using the specified pooling strategy.

    Args:
        pooling: "cls" for CLS token (default), "mean" for mean pooling
    """
    batch = tok(
        texts,
        padding=True,
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    ).to(device)
    out = mdl(**batch)

    if pooling == "mean":
        token_embeddings = out.last_hidden_state
        attention_mask = batch["attention_mask"].unsqueeze(-1)
        sum_embeddings = (token_embeddings * attention_mask).sum(dim=1)
        sum_mask = attention_mask.sum(dim=1).clamp(min=1e-9)
        v = sum_embeddings / sum_mask
    else:
        v = out.last_hidden_state[:, 0]

    v = F.normalize(v, p=2, dim=1)
    return v.detach().cpu().numpy().astype(np.float32)

def collapse_hits_to_concepts_scored(
    hits,
    topk: int,
    per_concept_terms: int = 5,
    query_section: Optional[str] = None,
    section_margin: float = 0.005,
    query_semantic_tag: Optional[str] = None,
    tag_margin: float = 0.01,
    type_first: bool = False,
):
    """
    Collapse Qdrant term-level hits -> concept-level candidates using scores.

    Concept score = max(hit.score) across terms for that concept.

    Filtering modes:
    - type_first=True: Rank all type-matched candidates first (by score), then
      unmatched candidates as fallback. Best when entity_type accuracy is high (>95%).
    - type_first=False (default): Soft tiebreaking - only promote type-matched
      candidates if they're within tag_margin of the top score.

    Section-based tiebreaking: When query_section is set and top candidates are
    within section_margin of each other, prefer the one with a matching section.
    """
    by_cid: Dict[str, Dict[str, Any]] = {}

    for h in hits:
        p = getattr(h, "payload", None) or {}
        if not isinstance(p, dict):
            continue

        cid = p.get("concept_id")
        if not cid:
            continue

        score = float(getattr(h, "score", 0.0))
        term = p.get("term")
        semantic_tag = p.get("semantic_tag")
        source = p.get("source")
        hit_section = p.get("section")

        # Track if any hit for this concept matches the query section
        section_match = (
            query_section is not None
            and hit_section is not None
            and hit_section == query_section
        )

        entry = by_cid.get(cid)
        if entry is None:
            entry = {
                "concept_id": cid,
                "concept_score": score,
                "best_term": term if isinstance(term, str) and term else None,
                "semantic_tag": semantic_tag,
                "source": source,
                "terms": [],
                "_seen_terms": set(),
                "_section_match": section_match,
            }
            by_cid[cid] = entry
        else:
            if score > entry["concept_score"]:
                entry["concept_score"] = score
                if isinstance(term, str) and term:
                    entry["best_term"] = term

            if entry.get("semantic_tag") is None and semantic_tag is not None:
                entry["semantic_tag"] = semantic_tag

            if section_match:
                entry["_section_match"] = True

        if isinstance(term, str) and term and term not in entry["_seen_terms"]:
            entry["_seen_terms"].add(term)
            entry["terms"].append((score, term))

    # Helper function for tag matching
    def tag_matches(candidate_tag: Optional[str], query_tag: str) -> bool:
        if candidate_tag is None:
            return False
        ct = candidate_tag.lower()
        qt = query_tag.lower()
        # Direct match
        if ct == qt:
            return True
        tag_families = {
            "finding": {"finding", "disorder"},
            "disorder": {"finding", "disorder"},
            "body structure": {"body structure", "morphologic abnormality", "cell structure"},
            "morphologic abnormality": {"body structure", "morphologic abnormality"},
            "cell structure": {"body structure", "cell structure"},
            "procedure": {"procedure", "regime/therapy"},
            "regime/therapy": {"procedure", "regime/therapy"},
        }
        family = tag_families.get(qt, {qt})
        return ct in family

    # Sort by score first
    ranked = sorted(
        by_cid.values(),
        key=lambda d: d["concept_score"],
        reverse=True
    )

    # Type-first ranking: all type-matched first, then unmatched as fallback
    if type_first and query_semantic_tag is not None and len(ranked) >= 2:
        type_matched = [r for r in ranked if tag_matches(r.get("semantic_tag"), query_semantic_tag)]
        type_unmatched = [r for r in ranked if not tag_matches(r.get("semantic_tag"), query_semantic_tag)]

        if type_matched:
            # Type-matched candidates first (sorted by score), then unmatched
            ranked = sorted(type_matched, key=lambda d: d["concept_score"], reverse=True)
            ranked += sorted(type_unmatched, key=lambda d: d["concept_score"], reverse=True)
        # else: no type matches, keep original ranking

    # Soft tiebreaking (only if not using type_first)
    elif len(ranked) >= 2:
        top_score = ranked[0]["concept_score"]

        # Section-based tiebreaking
        if query_section is not None and section_margin > 0:
            close_candidates = [r for r in ranked if top_score - r["concept_score"] <= section_margin]
            if len(close_candidates) > 1:
                section_matched = [r for r in close_candidates if r.get("_section_match")]
                if section_matched and not ranked[0].get("_section_match"):
                    best_match = max(section_matched, key=lambda d: d["concept_score"])
                    ranked.remove(best_match)
                    ranked.insert(0, best_match)
                    top_score = ranked[0]["concept_score"]  # Update for tag check

        # Semantic tag tiebreaking (soft)
        if query_semantic_tag is not None and tag_margin > 0:
            close_candidates = [r for r in ranked if top_score - r["concept_score"] <= tag_margin]
            if len(close_candidates) > 1:
                tag_matched = [r for r in close_candidates if tag_matches(r.get("semantic_tag"), query_semantic_tag)]
                if tag_matched and not tag_matches(ranked[0].get("semantic_tag"), query_semantic_tag):
                    best_match = max(tag_matched, key=lambda d: d["concept_score"])
                    ranked.remove(best_match)
                    ranked.insert(0, best_match)

    # Section tiebreaking also applies in type_first mode (within type-matched group)
    if type_first and query_section is not None and section_margin > 0 and len(ranked) >= 2:
        top_score = ranked[0]["concept_score"]
        close_candidates = [r for r in ranked if top_score - r["concept_score"] <= section_margin]
        if len(close_candidates) > 1:
            section_matched = [r for r in close_candidates if r.get("_section_match")]
            if section_matched and not ranked[0].get("_section_match"):
                best_match = max(section_matched, key=lambda d: d["concept_score"])
                ranked.remove(best_match)
                ranked.insert(0, best_match)

    ranked = ranked[:topk]

    for r in ranked:
        r["terms"] = [
            t for _, t in
            sorted(r["terms"], key=lambda x: x[0], reverse=True)[:per_concept_terms]
        ]
        r.pop("_seen_terms", None)
        r["section_match"] = r.pop("_section_match", False)
        if query_semantic_tag is not None:
            r["tag_match"] = tag_matches(r.get("semantic_tag"), query_semantic_tag)
        else:
            r["tag_match"] = None

    return ranked

def load_collection_metadata(collection: str) -> Dict[str, Any]:
    """Load collection metadata from meta.json if available."""
    meta_path = Path(f"research/data/snomedgraph/qdrant_state__{collection}/meta.json")
    if meta_path.exists():
        with open(meta_path, "r") as f:
            return json.load(f)
    return {}


def main():
    ap = argparse.ArgumentParser(
        description="Link predictions using Qdrant (supports hybrid and dense-only collections)"
    )
    ap.add_argument("--pred", required=True, help="Predictions CSV with note_id,start,end")
    ap.add_argument("--notes", required=True, help="Notes CSV with note_id,text")
    ap.add_argument("--out", required=True, help="Output CSV path")

    ap.add_argument("--qdrant-url", default=os.environ.get("QDRANT_URL", "http://localhost:6333"))
    ap.add_argument("--qdrant-api-key", default=os.environ.get("QDRANT_API_KEY"))
    ap.add_argument("--collection", default=os.environ.get("QDRANT_COLLECTION", "snomed_terms_sapbert_hybrid"))

    ap.add_argument("--sapbert-model", default=os.environ.get("SAPBERT_MODEL", "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"))
    ap.add_argument("--max-len", type=int, default=int(os.environ.get("MAX_LEN", "64")))
    ap.add_argument("--topn-terms", type=int, default=int(os.environ.get("TOPN_TERMS", "200")))
    ap.add_argument("--topk-concepts", type=int, default=int(os.environ.get("TOPK_CONCEPTS", "20")))
    ap.add_argument("--embed-batch", type=int, default=int(os.environ.get("EMBED_BATCH", "128")))
    ap.add_argument("--terms-per-concept", type=int, default=5)

    # Hybrid search specific (only used if collection supports it)
    ap.add_argument("--use-rrf", action="store_true", default=True,
                    help="Use RRF fusion for hybrid collections (default). If false, uses weighted combination.")
    ap.add_argument("--dense-weight", type=float, default=0.7,
                    help="Weight for dense vector if not using RRF (ignored if --use-rrf)")

    # Section-aware augmentation
    ap.add_argument("--use-section-augmentation", action="store_true", default=True,
                    help="Apply section-aware term augmentation to queries (matches indexing)")
    ap.add_argument("--no-section-augmentation", action="store_false", dest="use_section_augmentation",
                    help="Disable section-aware augmentation")

    # Section-based disambiguation
    ap.add_argument("--section-margin", type=float, default=0.005,
                    help="Score margin for section-based tiebreaking (0 to disable)")

    # Semantic tag soft filtering (uses entity_type from GLiNER if available)
    ap.add_argument("--tag-margin", type=float, default=0.01,
                    help="Score margin for semantic tag tiebreaking (0 to disable). "
                         "Uses entity_type column from predictions if available.")

    # Type-first ranking mode
    ap.add_argument("--type-first", action="store_true", default=False,
                    help="Enable type-first ranking: all type-matched candidates ranked first, "
                         "then unmatched as fallback. Best when entity_type accuracy is >95%%. "
                         "Overrides --tag-margin soft tiebreaking.")

    # Type-filter mode (filter at search time)
    ap.add_argument("--type-filter", action="store_true", default=False,
                    help="Filter Qdrant search to only return concepts matching the predicted entity type. "
                         "Falls back to unfiltered search if filtered results are insufficient.")
    ap.add_argument("--type-filter-min", type=int, default=10,
                    help="Minimum filtered results before falling back to unfiltered (default: 10)")

    # Embedding pooling strategy (auto-detected from collection if not specified)
    ap.add_argument("--pooling", type=str, choices=["cls", "mean"], default=None,
                    help="Pooling strategy for query embeddings: 'cls' (CLS token) or 'mean' (mean pooling). "
                         "Auto-detected from collection metadata if not specified.")

    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load collection metadata to determine hybrid_mode and pooling strategy
    collection_meta = load_collection_metadata(args.collection)

    # hybrid_mode is stored in run_signature, not at top level
    run_sig = collection_meta.get("run_signature", {}) if isinstance(collection_meta, dict) else {}
    hybrid_mode = run_sig.get("hybrid_mode") or collection_meta.get("hybrid_mode") or "hybrid"
    is_hybrid = hybrid_mode != "dense_only"

    # Auto-detect pooling strategy from collection metadata if not specified
    # Check both top-level and run_signature for pooling_strategy
    if args.pooling is None:
        detected_pooling = (
            collection_meta.get("pooling_strategy")
            or run_sig.get("pooling_strategy")
            or "cls"
        )
        args.pooling = detected_pooling
        print(f"Auto-detected pooling strategy from collection: {args.pooling}")
    else:
        # Validate user-specified pooling matches collection (check both locations)
        index_pooling = collection_meta.get("pooling_strategy") or run_sig.get("pooling_strategy")
        if index_pooling is not None and index_pooling != args.pooling:
            print(f"\nERROR: Pooling strategy mismatch!")
            print(f"  Collection '{args.collection}' was indexed with: {index_pooling}")
            print(f"  You requested: {args.pooling}")
            print(f"\nTo fix this, either:")
            print(f"  1. Use --pooling {index_pooling} to match the collection")
            print(f"  2. Re-index with the desired pooling strategy")
            sys.exit(1)

    print(f"Device: {device}")
    print(f"Pred: {args.pred}")
    print(f"Notes: {args.notes}")
    print(f"Qdrant: {args.qdrant_url} collection={args.collection}")
    print(f"Collection mode: {'HYBRID (dense + sparse)' if is_hybrid else 'DENSE-ONLY'}")
    if is_hybrid:
        print(f"Hybrid fusion: {'RRF' if args.use_rrf else f'weighted (dense={args.dense_weight:.2f})'}")
    print(f"Section augmentation: {'enabled' if args.use_section_augmentation else 'disabled'}")
    print(f"Section tiebreaking: {'margin=' + str(args.section_margin) if args.section_margin > 0 else 'disabled'}")
    if args.type_filter:
        print(f"Semantic tag filtering: TYPE-FILTER (search-time filter, fallback if <{args.type_filter_min} results)")
    elif args.type_first:
        print(f"Semantic tag filtering: TYPE-FIRST (post-ranking reorder)")
    else:
        print(f"Semantic tag tiebreaking: {'margin=' + str(args.tag_margin) if args.tag_margin > 0 else 'disabled'}")
    print(f"Pooling strategy: {args.pooling}")

    pred = pd.read_csv(args.pred, dtype={"note_id": str})
    notes = pd.read_csv(args.notes, dtype={"note_id": str, "text": str})

    note_text = dict(zip(notes["note_id"], notes["text"]))

    # Check if entity_type column exists (from GLiNER predictions)
    has_entity_type = "entity_type" in pred.columns
    if has_entity_type and (args.tag_margin > 0 or args.type_first or args.type_filter):
        mode = "TYPE-FILTER search" if args.type_filter else ("TYPE-FIRST ranking" if args.type_first else "soft filtering")
        print(f"\nFound entity_type column - will use for semantic tag {mode}")
        print(f"Entity type distribution:")
        print(pred["entity_type"].value_counts())
    elif args.tag_margin > 0 or args.type_first or args.type_filter:
        print(f"\nNo entity_type column found - semantic tag filtering disabled")

    # Pre-compute sections for each note (for section-aware augmentation)
    note_sections = {}
    if args.use_section_augmentation:
        print("\nExtracting sections from notes...")
        for note_id, text in tqdm(note_text.items(), desc="Parsing sections"):
            if text:
                note_sections[note_id] = extract_sections(text)
            else:
                note_sections[note_id] = {}

    def slice_mention_with_section(row) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """Returns (raw_mention, augmented_mention, section)."""
        txt = note_text.get(str(row["note_id"]), "")
        if not isinstance(txt, str) or not txt:
            return None, None, None
        try:
            s = int(row["start"])
            e = int(row["end"])
            if s < 0 or e <= s or e > len(txt):
                return None, None, None

            raw = clean_mention(txt[s:e])
            if raw is None:
                return None, None, None

            # Get section for this span
            section = None
            if args.use_section_augmentation:
                sections = note_sections.get(str(row["note_id"]), {})
                section = get_section_for_span(sections, s, e)

            # Augment based on section (same as indexing)
            augmented = augment_term_by_section(raw, section) if args.use_section_augmentation else raw

            return raw, augmented, section
        except Exception:
            return None, None, None

    # Extract mentions with section info
    results = pred.apply(slice_mention_with_section, axis=1, result_type="expand")
    pred["mention_raw"] = results[0]
    pred["mention"] = results[1]
    pred["section"] = results[2]

    pred = pred[pred["mention"].notna()].reset_index(drop=True)

    print(f"Rows after slicing+cleaning: {len(pred):,}")

    if args.use_section_augmentation:
        section_counts = pred["section"].value_counts(dropna=False)
        print(f"\nSection distribution (top 10):")
        print(section_counts.head(10))

    # Load BM25 encoder only for hybrid collections
    sparse_encoder = None
    if is_hybrid:
        print("\nLoading BM25 encoder for hybrid search...")
        bm25_path = Path(f"research/data/snomedgraph/qdrant_state__{args.collection}/bm25_encoder.pkl")

        if not bm25_path.exists():
            print(f"ERROR: BM25 encoder not found: {bm25_path}")
            print("The encoder should have been saved during indexing.")
            print("Please run index_qdrant_hybrid_cls.py first with the same collection name.")
            return

        with open(bm25_path, "rb") as f:
            bm25_state = pickle.load(f)

        sparse_encoder = BM25SparseEncoder(k1=bm25_state["k1"], b=bm25_state["b"])
        sparse_encoder.vocab = bm25_state["vocab"]
        sparse_encoder.idf = bm25_state["idf"]
        sparse_encoder.avgdl = bm25_state["avgdl"]
        sparse_encoder.num_docs = bm25_state["num_docs"]

        print(f"Loaded BM25 encoder:")
        print(f"  Vocab size: {len(sparse_encoder.vocab):,}")
        print(f"  Num docs: {sparse_encoder.num_docs:,}")
        print(f"  Avg doc length: {sparse_encoder.avgdl:.2f}")
    else:
        print("\nDense-only collection - skipping BM25 encoder")

    client = connect_qdrant(args.qdrant_url, args.qdrant_api_key)
    tok = AutoTokenizer.from_pretrained(args.sapbert_model)
    mdl = AutoModel.from_pretrained(args.sapbert_model).to(device).eval()

    out_rows: List[Dict[str, Any]] = []
    mentions = pred["mention"].tolist()

    for i in range(0, len(mentions), args.embed_batch):
        chunk = mentions[i:i + args.embed_batch]
        dense_vecs = embed_batch(tok, mdl, chunk, device, args.max_len, pooling=args.pooling)

        if is_hybrid:
            sparse_vecs = [sparse_encoder.encode(m) for m in chunk]

            if args.use_rrf:
                requests = []
                for dense_vec, sparse_vec in zip(dense_vecs, sparse_vecs):
                    requests.append(
                        QueryRequest(
                            prefetch=[
                                Prefetch(
                                    query=dense_vec.tolist(),
                                    using="dense",
                                    limit=args.topn_terms,
                                ),
                                Prefetch(
                                    query=sparse_vec,
                                    using="sparse",
                                    limit=args.topn_terms,
                                ),
                            ],
                            query={"fusion": "rrf"},
                            limit=args.topn_terms,
                            with_payload=True,
                        )
                    )

                results = client.query_batch_points(
                    collection_name=args.collection,
                    requests=requests,
                )
            else:
                sparse_weight = 1.0 - args.dense_weight
                requests = []
                for dense_vec, sparse_vec in zip(dense_vecs, sparse_vecs):
                    requests.append(
                        QueryRequest(
                            query=[
                                (dense_vec.tolist(), args.dense_weight),
                                (sparse_vec, sparse_weight),
                            ],
                            using=["dense", "sparse"],
                            limit=args.topn_terms,
                            with_payload=True,
                        )
                    )

                results = client.query_batch_points(
                    collection_name=args.collection,
                    requests=requests,
                )
        else:
            # Dense-only: use query_batch_points with simple vector query
            # Build filters if type-filter is enabled
            filters = []
            if args.type_filter and has_entity_type:
                for k in range(len(chunk)):
                    row = pred.iloc[i + k]
                    et = row.get("entity_type", "")
                    if pd.notna(et) and isinstance(et, str) and et.strip():
                        filters.append(build_semantic_tag_filter(et))
                    else:
                        filters.append(None)
            else:
                filters = [None] * len(chunk)

            requests = []
            for dense_vec, filt in zip(dense_vecs, filters):
                requests.append(
                    QueryRequest(
                        query=dense_vec.tolist(),
                        limit=args.topn_terms,
                        with_payload=True,
                        filter=filt,
                    )
                )

            results = client.query_batch_points(
                collection_name=args.collection,
                requests=requests,
            )

            # Fallback for filtered queries with too few results
            if args.type_filter:
                results_list = list(results)
                for k, res in enumerate(results_list):
                    hits = res.points if hasattr(res, "points") else res
                    if filters[k] is not None and len(hits) < args.type_filter_min:
                        # Redo search without filter
                        fallback_res = client.query_batch_points(
                            collection_name=args.collection,
                            requests=[
                                QueryRequest(
                                    query=dense_vecs[k].tolist(),
                                    limit=args.topn_terms,
                                    with_payload=True,
                                )
                            ],
                        )
                        results_list[k] = fallback_res[0]
                results = results_list

        for j, res in enumerate(results):
            row = pred.iloc[i + j]
            query_section = row["section"] if args.section_margin > 0 else None

            query_semantic_tag = None
            if has_entity_type and (args.tag_margin > 0 or args.type_first):
                et = row["entity_type"]
                if pd.notna(et) and isinstance(et, str) and et.strip():
                    query_semantic_tag = et.strip().lower()

            hits = res.points if hasattr(res, "points") else res
            ranked = collapse_hits_to_concepts_scored(
                hits,
                topk=args.topk_concepts,
                per_concept_terms=args.terms_per_concept,
                query_section=query_section,
                section_margin=args.section_margin,
                query_semantic_tag=query_semantic_tag,
                tag_margin=args.tag_margin,
                type_first=args.type_first,
            )

            top1 = ranked[0]["concept_id"] if ranked else None
            top1_score = ranked[0]["concept_score"] if ranked else None
            top1_tag = ranked[0].get("semantic_tag") if ranked else None
            top1_best_term = ranked[0].get("best_term") if ranked else None
            top1_source = ranked[0].get("source") if ranked else None

            cand_ids = [r["concept_id"] for r in ranked]
            cand_scores = [f"{r['concept_score']:.6f}" for r in ranked]
            cand_tags = [str(r.get("semantic_tag") or "") for r in ranked]
            cand_terms = [";".join(r.get("terms", [])) for r in ranked]
            cand_sources = [str(r.get("source") or "") for r in ranked]

            top1_section_match = ranked[0].get("section_match", False) if ranked else False
            top1_tag_match = ranked[0].get("tag_match") if ranked else None

            out_row = {
                "note_id": str(row["note_id"]),
                "start": int(row["start"]),
                "end": int(row["end"]),
                "mention_raw": row["mention_raw"],
                "mention": row["mention"],
                "section": row["section"],

                "concept_id": top1,
                "concept_score": top1_score,
                "semantic_tag": top1_tag,
                "best_term": top1_best_term,
                "source": top1_source,
                "section_match": top1_section_match,

                "concept_candidates": "|".join(cand_ids),
                "candidate_scores": "|".join(cand_scores),
                "candidate_semantic_tags": "|".join(cand_tags),
                "candidate_terms": "|".join(cand_terms),
                "candidate_sources": "|".join(cand_sources),
            }

            if has_entity_type:
                out_row["entity_type"] = row["entity_type"]
                out_row["tag_match"] = top1_tag_match

            out_rows.append(out_row)

        done = min(i + args.embed_batch, len(mentions))
        if done % (args.embed_batch * 10) == 0 or done == len(mentions):
            print(f"Linked {done:,}/{len(mentions):,}")

        if device == "cuda" and (i // args.embed_batch) % 50 == 0:
            torch.cuda.empty_cache()

    out = pd.DataFrame(out_rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"\nWrote: {args.out}")
    print(f"Total rows: {len(out):,}")
    
    # Summary stats
    print("\nSummary:")
    print(f"  Linked: {out['concept_id'].notna().sum():,}/{len(out):,}")
    if "source" in out.columns:
        print("\nTop concept sources:")
        print(out['source'].value_counts().head(10))

if __name__ == "__main__":
    main()


# Usage examples:
#
# HYBRID collection (dense + BM25 sparse):
# export QDRANT_COLLECTION=snomed_terms_sapbert_hybrid_cls \
# python research/scripts/full_pipeline/link_preds_any_qdrant.py \
#   --pred research/results/gliner_short_v2/test_predictions_final_only_vote1.csv
#   --notes research/data/mimic-iv_notes_test_set.csv \
#   --out research/results/gliner_short_v2/test_predictions_final_only_vote1_linked_hybrid.csv \
#   --topn-terms 2500 \
#   --topk-concepts 50
#
# DENSE-ONLY collection (mean pooling):
# export QDRANT_COLLECTION=snomed_terms_sapbert_meanpool
# python research/scripts/full_pipeline/link_preds_any_qdrant.py \
#   --pred predictions.csv \
#   --notes notes.csv \
#   --out linked_meanpool.csv \
#   --topn-terms 2500 \
#   --topk-concepts 50
#
# The linker auto-detects collection type from metadata and adjusts accordingly.
