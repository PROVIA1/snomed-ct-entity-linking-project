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

def collapse_hits_to_concepts(hits, topk: int) -> List[str]:
    best: Dict[str, float] = {}
    for h in hits:
        p = getattr(h, "payload", None) or {}
        s = float(getattr(h, "score", 0.0))
        cid = p.get("concept_id") if isinstance(p, dict) else None
        if not cid:
            continue
        if (cid not in best) or (s > best[cid]):
            best[cid] = s
    ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)[:topk]
    return [cid for cid, _ in ranked]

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
            return clean_mention(txt[s:e])  # <-- SAME cleaning as indexing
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
            cands = collapse_hits_to_concepts(hits, args.topk_concepts)
            top1 = cands[0] if cands else None

            out_rows.append({
                "note_id": str(row["note_id"]),
                "start": int(row["start"]),
                "end": int(row["end"]),
                "mention": row["mention"],
                "concept_id": top1,
                "concept_candidates": "|".join(cands),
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
# export QDRANT_COLLECTION="snomed_terms_sapbert_augmented_v2"

# python research/scripts/full_pipeline/link_preds_qdrant.py \
#   --pred research/results/finetuned/test_mention_predictions-v2-cleaned.csv \
#   --notes research/data/mimic-iv_notes_test_set.csv \
#   --out  research/results/finetuned/test_mention_predictions-v2-cleaned__linked.csv \
#   --topn-terms 2000 \
#   --topk-concepts 500 \
#   --max-len 64 \
#   --embed-batch 64

