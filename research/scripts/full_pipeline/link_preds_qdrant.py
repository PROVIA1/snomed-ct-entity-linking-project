#!/usr/bin/env python3
from __future__ import annotations

import argparse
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
from qdrant_client.models import SearchParams

# -----------------------------
# CLEANING (MATCHES INDEXING)
# -----------------------------
def clean_mention(text: str) -> Optional[str]:
    if text is None:
        return None
    s = str(text)
    s = re.sub(r"\s+", " ", s).strip()
    if not s:
        return None
    if len(s) < 2:
        return None
    if len(s) > 200:
        return None
    return s

# -----------------------------
# QDRANT + EMBEDDING
# -----------------------------
def connect_qdrant(url: str, api_key: Optional[str]) -> QdrantClient:
    if api_key:
        return QdrantClient(url=url, api_key=api_key, timeout=180)
    return QdrantClient(url=url, timeout=180)

@torch.inference_mode()
def embed_batch(tok, mdl, texts: List[str], device: str, max_len: int) -> np.ndarray:
    batch = tok(
        texts,
        padding=True,
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    ).to(device)
    out = mdl(**batch)
    v = out.last_hidden_state[:, 0]
    v = F.normalize(v, p=2, dim=1)
    return v.detach().cpu().numpy().astype(np.float32)

def collapse_hits_to_concepts_scored(hits, topk: int, per_concept_terms: int = 5):
    """
    Collapse Qdrant term-level hits -> concept-level candidates using scores.

    Concept score = max(hit.score) across terms for that concept.
    Keeps best_term safely (never overwritten by None) and semantic_tag.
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

        entry = by_cid.get(cid)
        if entry is None:
            entry = {
                "concept_id": cid,
                "concept_score": score,
                "best_term": term if isinstance(term, str) and term else None,
                "semantic_tag": semantic_tag,
                "terms": [],              # list of (score, term)
                "_seen_terms": set(),
            }
            by_cid[cid] = entry
        else:
            # update best score
            if score > entry["concept_score"]:
                entry["concept_score"] = score
                # only overwrite best_term if the new one is valid
                if isinstance(term, str) and term:
                    entry["best_term"] = term

            # fill semantic tag if missing
            if entry.get("semantic_tag") is None and semantic_tag is not None:
                entry["semantic_tag"] = semantic_tag

        # collect a few top terms (dedup)
        if isinstance(term, str) and term and term not in entry["_seen_terms"]:
            entry["_seen_terms"].add(term)
            entry["terms"].append((score, term))

    # rank concepts by concept_score
    ranked = sorted(
        by_cid.values(),
        key=lambda d: d["concept_score"],
        reverse=True
    )[:topk]

    # keep top N terms per concept
    for r in ranked:
        r["terms"] = [
            t for _, t in
            sorted(r["terms"], key=lambda x: x[0], reverse=True)[:per_concept_terms]
        ]
        r.pop("_seen_terms", None)

    return ranked

# -----------------------------
# MAIN
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="Predictions CSV with note_id,start,end")
    ap.add_argument("--notes", required=True, help="Notes CSV with note_id,text")
    ap.add_argument("--out", required=True, help="Output CSV path")

    ap.add_argument("--qdrant-url", default=os.environ.get("QDRANT_URL", "http://localhost:6333"))
    ap.add_argument("--qdrant-api-key", default=os.environ.get("QDRANT_API_KEY"))
    ap.add_argument("--collection", default=os.environ.get("QDRANT_COLLECTION", "snomed_terms_sapbert"))

    ap.add_argument("--sapbert-model", default=os.environ.get("SAPBERT_MODEL", "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"))
    ap.add_argument("--max-len", type=int, default=int(os.environ.get("MAX_LEN", "64")))
    ap.add_argument("--topn-terms", type=int, default=int(os.environ.get("TOPN_TERMS", "200")))
    ap.add_argument("--topk-concepts", type=int, default=int(os.environ.get("TOPK_CONCEPTS", "20")))
    ap.add_argument("--embed-batch", type=int, default=int(os.environ.get("EMBED_BATCH", "128")))
    ap.add_argument("--terms-per-concept", type=int, default=5)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Pred: {args.pred}")
    print(f"Notes: {args.notes}")
    print(f"Qdrant: {args.qdrant_url} collection={args.collection}")

    pred = pd.read_csv(args.pred, dtype={"note_id": str})
    notes = pd.read_csv(args.notes, dtype={"note_id": str, "text": str})

    # Build note_id -> text map for fast slicing
    note_text = dict(zip(notes["note_id"], notes["text"]))

    # Slice mention strings from note text (end-exclusive)
    def slice_mention(row) -> Optional[str]:
        txt = note_text.get(str(row["note_id"]), "")
        if not isinstance(txt, str) or not txt:
            return None
        try:
            s = int(row["start"]); e = int(row["end"])
            if s < 0 or e <= s or e > len(txt):
                return None
            return clean_mention(txt[s:e])  
        except Exception:
            return None

    pred["mention"] = pred.apply(slice_mention, axis=1)
    pred = pred[pred["mention"].notna()].reset_index(drop=True)

    print(f"Rows after slicing+cleaning: {len(pred):,}")

    client = connect_qdrant(args.qdrant_url, args.qdrant_api_key)
    tok = AutoTokenizer.from_pretrained(args.sapbert_model)
    mdl = AutoModel.from_pretrained(args.sapbert_model).to(device).eval()

    out_rows: List[Dict[str, Any]] = []

    mentions = pred["mention"].tolist()

    for i in range(0, len(mentions), args.embed_batch):
        chunk = mentions[i:i + args.embed_batch]
        vecs = embed_batch(tok, mdl, chunk, device, args.max_len)

        for j, vec in enumerate(vecs):
            row = pred.iloc[i + j]
            result = client.query_points(
                collection_name=args.collection,
                query=vec.tolist(),
                limit=args.topn_terms,
                with_payload=True,
                search_params=SearchParams(hnsw_ef=256, exact=True),
            )
            hits = result.points if hasattr(result, "points") else result
            ranked = collapse_hits_to_concepts_scored(
                hits,
                topk=args.topk_concepts,
                per_concept_terms=args.terms_per_concept,
            )
            top1 = ranked[0]["concept_id"] if ranked else None
            top1_score = ranked[0]["concept_score"] if ranked else None
            top1_tag = ranked[0].get("semantic_tag") if ranked else None
            top1_best_term = ranked[0].get("best_term") if ranked else None

            # flatten candidates (you can keep JSON, but CSV-friendly is pipe+semicolon)
            cand_ids = [r["concept_id"] for r in ranked]
            cand_scores = [f"{r['concept_score']:.6f}" for r in ranked]
            cand_tags = [str(r.get("semantic_tag") or "") for r in ranked]
            cand_terms = [";".join(r.get("terms", [])) for r in ranked]


            out_rows.append({
                "note_id": str(row["note_id"]),
                "start": int(row["start"]),
                "end": int(row["end"]),
                "mention": row["mention"],

                "concept_id": top1,
                "concept_score": top1_score,
                "semantic_tag": top1_tag,
                "best_term": top1_best_term,

                "concept_candidates": "|".join(cand_ids),
                "candidate_scores": "|".join(cand_scores),
                "candidate_semantic_tags": "|".join(cand_tags),
                "candidate_terms": "|".join(cand_terms),
                
            })


        done = min(i + args.embed_batch, len(mentions))
        if done % (args.embed_batch * 10) == 0 or done == len(mentions):
            print(f"Linked {done:,}/{len(mentions):,}")

    out = pd.DataFrame(out_rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"Wrote: {args.out} rows={len(out):,}")

if __name__ == "__main__":
    main()



# export QDRANT_URL="http://localhost:6333"
# export QDRANT_COLLECTION="snomed_terms_sapbert_augmented_v3"

# python research/scripts/full_pipeline/link_preds_qdrant.py \
#   --pred research/results/finetuned/test_mention_predictions-v2-cleaned.csv \
#   --notes research/data/mimic-iv_notes_test_set.csv \
#   --out  research/results/finetuned/test_mention_predictions-v2-cleaned__linked_2.csv \
#   --topn-terms 2000 \
#   --topk-concepts 500 \
#   --max-len 64 \
#   --embed-batch 64

