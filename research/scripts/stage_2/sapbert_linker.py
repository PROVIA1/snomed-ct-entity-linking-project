#!/usr/bin/env python3
"""
SapBERT-based entity linker for SNOMED concept linking.

Uses dense semantic search with mean pooling embeddings.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import List, Dict, Optional, Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
from qdrant_client import QdrantClient
from qdrant_client.models import QueryRequest, Filter, FieldCondition, MatchAny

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


def connect_qdrant(url: str, api_key: Optional[str]) -> QdrantClient:
    if api_key:
        return QdrantClient(url=url, api_key=api_key, timeout=180)
    return QdrantClient(url=url, timeout=180)

@torch.inference_mode()
def embed_batch(tok, mdl, texts: List[str], device: str, max_len: int, pooling: str = "cls") -> np.ndarray:
    """Embed texts using CLS token or mean pooling."""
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

def load_collection_metadata(collection: str) -> Dict[str, Any]:
    """Load collection metadata from meta.json if available."""
    meta_path = Path(f"research/data/snomedgraph/qdrant_state__{collection}/meta.json")
    if meta_path.exists():
        with open(meta_path, "r") as f:
            return json.load(f)
    return {}


def main():
    ap = argparse.ArgumentParser(
        description="SapBERT-based SNOMED entity linker"
    )
    ap.add_argument("--pred", required=True, help="Predictions CSV with note_id,start,end")
    ap.add_argument("--notes", required=True, help="Notes CSV with note_id,text")
    ap.add_argument("--out", required=True, help="Output CSV path")

    ap.add_argument("--qdrant-url", default=os.environ.get("QDRANT_URL", "http://localhost:6333"))
    ap.add_argument("--qdrant-api-key", default=os.environ.get("QDRANT_API_KEY"))
    ap.add_argument("--collection", default=os.environ.get("QDRANT_COLLECTION", "snomed_terms_sapbert_meanpool"))

    ap.add_argument("--sapbert-model", default=os.environ.get("SAPBERT_MODEL", "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"))
    ap.add_argument("--max-len", type=int, default=int(os.environ.get("MAX_LEN", "128")))
    ap.add_argument("--topn-terms", type=int, default=int(os.environ.get("TOPN_TERMS", "5000")))
    ap.add_argument("--topk-concepts", type=int, default=int(os.environ.get("TOPK_CONCEPTS", "20")))
    ap.add_argument("--embed-batch", type=int, default=int(os.environ.get("EMBED_BATCH", "256")))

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

    # Load collection metadata
    collection_meta = load_collection_metadata(args.collection)
    run_sig = collection_meta.get("run_signature", {}) if isinstance(collection_meta, dict) else {}

    # Auto-detect pooling strategy from collection metadata
    if args.pooling is None:
        detected_pooling = (
            collection_meta.get("pooling_strategy")
            or run_sig.get("pooling_strategy")
            or "mean"
        )
        args.pooling = detected_pooling
        print(f"Pooling strategy: {args.pooling}")

    print(f"Device: {device}")
    print(f"Pred: {args.pred}")
    print(f"Notes: {args.notes}")
    print(f"Qdrant: {args.qdrant_url} collection={args.collection}")

    pred = pd.read_csv(args.pred, dtype={"note_id": str})
    notes = pd.read_csv(args.notes, dtype={"note_id": str, "text": str})

    note_text = dict(zip(notes["note_id"], notes["text"]))

    # Check if entity_type column exists (from GLiNER predictions)
    has_entity_type = "entity_type" in pred.columns
    if has_entity_type and args.type_filter:
        print(f"\nFound entity_type column - will use for TYPE-FILTER search")
        print(f"Entity type distribution:")
        print(pred["entity_type"].value_counts())
    elif args.type_filter:
        print(f"\nNo entity_type column found - type filtering disabled")

    def slice_mention(row) -> Optional[str]:
        """Extract and clean mention from note text."""
        txt = note_text.get(str(row["note_id"]), "")
        if not isinstance(txt, str) or not txt:
            return None
        try:
            s = int(row["start"])
            e = int(row["end"])
            if s < 0 or e <= s or e > len(txt):
                return None
            return clean_mention(txt[s:e])
        except Exception:
            return None

    # Extract mentions
    pred["mention_raw"] = pred.apply(slice_mention, axis=1)
    pred["mention"] = pred["mention_raw"]

    pred = pred[pred["mention"].notna()].reset_index(drop=True)

    print(f"Rows after slicing+cleaning: {len(pred):,}")

    client = connect_qdrant(args.qdrant_url, args.qdrant_api_key)
    tok = AutoTokenizer.from_pretrained(args.sapbert_model)
    mdl = AutoModel.from_pretrained(args.sapbert_model).to(device).eval()

    out_rows: List[Dict[str, Any]] = []
    mentions = pred["mention"].tolist()

    for i in range(0, len(mentions), args.embed_batch):
        chunk = mentions[i:i + args.embed_batch]
        dense_vecs = embed_batch(tok, mdl, chunk, device, args.max_len, pooling=args.pooling)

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

            hits = res.points if hasattr(res, "points") else res
            ranked = dedupe_hits_to_concepts(hits, topk=args.topk_concepts)

            top1 = ranked[0]["concept_id"] if ranked else None
            top1_score = ranked[0]["score"] if ranked else None
            top1_tag = ranked[0].get("semantic_tag") if ranked else None
            top1_term = ranked[0].get("matched_term") if ranked else None
            top1_source = ranked[0].get("source") if ranked else None

            cand_ids = [r["concept_id"] for r in ranked]
            cand_scores = [f"{r['score']:.6f}" for r in ranked]
            cand_tags = [str(r.get("semantic_tag") or "") for r in ranked]
            cand_sources = [str(r.get("source") or "") for r in ranked]

            out_row = {
                "note_id": str(row["note_id"]),
                "start": int(row["start"]),
                "end": int(row["end"]),
                "mention_raw": row["mention_raw"],
                "mention": row["mention"],

                "concept_id": top1,
                "score": top1_score,
                "semantic_tag": top1_tag,
                "matched_term": top1_term,
                "source": top1_source,

                "concept_candidates": "|".join(cand_ids),
                "candidate_scores": "|".join(cand_scores),
                "candidate_semantic_tags": "|".join(cand_tags),
                "candidate_sources": "|".join(cand_sources),
            }

            if has_entity_type:
                out_row["entity_type"] = row["entity_type"]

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


# Usage:
#
# python sapbert_linker.py \
#   --pred predictions.csv \
#   --notes notes.csv \
#   --out linked.csv \
#   --topn-terms 2500 \
#   --topk-concepts 50
