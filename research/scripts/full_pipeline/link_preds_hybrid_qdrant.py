#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import List, Dict, Optional, Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
from qdrant_client import QdrantClient
from qdrant_client.models import SparseVector, QueryRequest, Query, Prefetch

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
# BM25 SPARSE ENCODER
# -----------------------------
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
            }
            by_cid[cid] = entry
        else:
            if score > entry["concept_score"]:
                entry["concept_score"] = score
                if isinstance(term, str) and term:
                    entry["best_term"] = term

            if entry.get("semantic_tag") is None and semantic_tag is not None:
                entry["semantic_tag"] = semantic_tag

        if isinstance(term, str) and term and term not in entry["_seen_terms"]:
            entry["_seen_terms"].add(term)
            entry["terms"].append((score, term))

    ranked = sorted(
        by_cid.values(),
        key=lambda d: d["concept_score"],
        reverse=True
    )[:topk]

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
    ap = argparse.ArgumentParser(description="Link predictions using hybrid search (dense + sparse)")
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
    
    # Hybrid search specific
    ap.add_argument("--use-rrf", action="store_true", default=True, 
                    help="Use RRF fusion (default). If false, uses weighted combination.")
    ap.add_argument("--dense-weight", type=float, default=0.7,
                    help="Weight for dense vector if not using RRF (ignored if --use-rrf)")
    
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Pred: {args.pred}")
    print(f"Notes: {args.notes}")
    print(f"Qdrant: {args.qdrant_url} collection={args.collection}")
    print(f"Hybrid mode: {'RRF fusion' if args.use_rrf else f'weighted (dense={args.dense_weight:.2f})'}")

    pred = pd.read_csv(args.pred, dtype={"note_id": str})
    notes = pd.read_csv(args.notes, dtype={"note_id": str, "text": str})

    note_text = dict(zip(notes["note_id"], notes["text"]))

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

    # Load pre-fitted BM25 encoder (CRITICAL: must use same vocab as indexing)
    print("\nLoading BM25 encoder...")
    bm25_path = Path(f"research/data/snomedgraph/qdrant_state__{args.collection}/bm25_encoder.pkl")
    
    if not bm25_path.exists():
        print(f"ERROR: BM25 encoder not found: {bm25_path}")
        print("The encoder should have been saved during indexing.")
        print("Please run index_qdrant_hybrid.py first with the same collection name.")
        return
    
    import pickle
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

    client = connect_qdrant(args.qdrant_url, args.qdrant_api_key)
    tok = AutoTokenizer.from_pretrained(args.sapbert_model)
    mdl = AutoModel.from_pretrained(args.sapbert_model).to(device).eval()

    out_rows: List[Dict[str, Any]] = []
    mentions = pred["mention"].tolist()

    for i in range(0, len(mentions), args.embed_batch):
        chunk = mentions[i:i + args.embed_batch]
        
        # Encode dense vectors
        dense_vecs = embed_batch(tok, mdl, chunk, device, args.max_len)
        
        # Encode sparse vectors
        sparse_vecs = [sparse_encoder.encode(m) for m in chunk]

        # Build hybrid queries
        if args.use_rrf:
            # RRF fusion (recommended)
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
            # Weighted combination (fallback)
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

        # Process results
        for j, res in enumerate(results):
            row = pred.iloc[i + j]
            
            hits = res.points if hasattr(res, "points") else res
            ranked = collapse_hits_to_concepts_scored(
                hits,
                topk=args.topk_concepts,
                per_concept_terms=args.terms_per_concept,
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

            out_rows.append({
                "note_id": str(row["note_id"]),
                "start": int(row["start"]),
                "end": int(row["end"]),
                "mention": row["mention"],

                "concept_id": top1,
                "concept_score": top1_score,
                "semantic_tag": top1_tag,
                "best_term": top1_best_term,
                "source": top1_source,

                "concept_candidates": "|".join(cand_ids),
                "candidate_scores": "|".join(cand_scores),
                "candidate_semantic_tags": "|".join(cand_tags),
                "candidate_terms": "|".join(cand_terms),
                "candidate_sources": "|".join(cand_sources),
            })

        done = min(i + args.embed_batch, len(mentions))
        if done % (args.embed_batch * 10) == 0 or done == len(mentions):
            print(f"Linked {done:,}/{len(mentions):,}")

        # Free GPU cache periodically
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


# export QDRANT_COLLECTION=snomed_terms_sapbert_hybrid_dense_sparse_v1
# python research/scripts/full_pipeline/link_preds_hybrid_qdrant.py \
#   --pred research/results/gliner_model_output/merged_gliner_ensemble_mentions_test_v2.csv \
#   --notes research/data/mimic-iv_notes_test_set.csv \
#   --out research/results/full_pipeline/merged_gliner_ensemble_mentions_test__hybrid_linked_v2.csv \
#   --topn-terms 2000 \
#   --topk-concepts 500

