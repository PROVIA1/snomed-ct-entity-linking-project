# #!/usr/bin/env python3
# from __future__ import annotations

# import argparse
# import os
# from collections import defaultdict
# from pathlib import Path
# from typing import List, Dict, Any, Optional, Tuple

# import numpy as np
# import pandas as pd
# import torch
# import torch.nn.functional as F
# from qdrant_client import QdrantClient
# from transformers import AutoTokenizer, AutoModel

# # -----------------------------
# # CONFIG
# # -----------------------------
# NOTES_PATH = Path("research/data/mimic-iv_notes_training_set.csv")
# ANN_PATH   = Path("research/data/train_annotations.csv")



# QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")
# QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY")
# COLLECTION = os.environ.get("QDRANT_COLLECTION", "snomed_terms_sapbert")

# MODEL_NAME = os.environ.get("SAPBERT_MODEL", "cambridgeltl/SapBERT-from-PubMedBERT-fulltext")
# MAX_LEN = int(os.environ.get("MAX_LEN", "64"))

# # -----------------------------
# # QDRANT
# # -----------------------------
# def connect_qdrant() -> QdrantClient:
#     if QDRANT_API_KEY:
#         return QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=180)
#     return QdrantClient(url=QDRANT_URL, timeout=180)


# # -----------------------------
# # EMBEDDING
# # -----------------------------
# @torch.inference_mode()
# def embed_batch(tok, mdl, texts: List[str], device: str, max_len: int) -> np.ndarray:
#     batch = tok(
#         texts,
#         padding=True,
#         truncation=True,
#         max_length=max_len,
#         return_tensors="pt",
#     ).to(device)
#     out = mdl(**batch)
#     v = out.last_hidden_state[:, 0]
#     v = F.normalize(v, p=2, dim=1)
#     return v.detach().cpu().numpy().astype(np.float32)


# # -----------------------------
# # DATA
# # -----------------------------
# def load_examples(n: Optional[int] = None, seed: int = 0) -> pd.DataFrame:
#     notes = pd.read_csv(NOTES_PATH)
#     ann = pd.read_csv(ANN_PATH)

#     note_text = dict(zip(notes["note_id"], notes["text"]))

#     def extract(row):
#         txt = note_text.get(row["note_id"], "")
#         try:
#             return txt[int(row["start"]):int(row["end"])]
#         except Exception:
#             return ""

#     ann["mention"] = ann.apply(extract, axis=1).astype(str).str.strip()
#     ann["concept_id"] = ann["concept_id"].astype(str)

#     ann = ann[ann["mention"] != ""].reset_index(drop=True)

#     total = len(ann)
#     if n is not None:
#         ann = ann.sample(n, random_state=seed).reset_index(drop=True)

#     print(f"Examples: {len(ann):,} (from {total:,})")
#     return ann


# # -----------------------------
# # COLLAPSE: term hits -> concept candidates
# # -----------------------------
# def collapse_hits_to_concepts(hits, topK_concepts: int) -> List[str]:
#     """
#     hits: list of qdrant scored points (term-level points or tuples)
#     returns: ranked concept_id list
#     """
#     best: Dict[str, float] = {}
#     for h in hits:
#         # Handle tuple format: (ScoredPoint, score) or just ScoredPoint
#         if isinstance(h, tuple):
#             point, score = h
#             p = point.payload if hasattr(point, 'payload') else {}
#             s = float(score)
#         else:
#             # Handle ScoredPoint object
#             p = h.payload if hasattr(h, 'payload') else {}
#             s = float(h.score) if hasattr(h, 'score') else 0.0
        
#         cid = p.get("concept_id") if isinstance(p, dict) else None
#         if not cid:
#             continue
        
#         if (cid not in best) or (s > best[cid]):
#             best[cid] = s

#     ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)[:topK_concepts]
#     return [cid for cid, _ in ranked]


# # -----------------------------
# # EVAL
# # -----------------------------
# def recall_at_k(ranks: List[Optional[int]], k: int) -> float:
#     # rank is 1-based; None = miss
#     hits = 0
#     for r in ranks:
#         if r is not None and r <= k:
#             hits += 1
#     return hits / len(ranks) if ranks else 0.0


# def main():
#     ap = argparse.ArgumentParser(description="Evaluate candidate generation from Qdrant index (mention-only).")
#     ap.add_argument("--n", type=int, default=None, help="Evaluate on N examples (default: ALL).")
#     ap.add_argument("--seed", type=int, default=0)
#     ap.add_argument("--embed-batch", type=int, default=64, help="Batch size for GPU embedding.")
#     ap.add_argument("--qdrant-batch", type=int, default=64, help="Batch size for Qdrant search_batch.")
#     ap.add_argument("--topN_terms", type=int, default=100, help="Retrieve top-N term points from Qdrant per query.")
#     ap.add_argument("--topK_concepts", type=int, default=50, help="Collapse to top-K concept candidates.")
#     ap.add_argument("--max-len", type=int, default=MAX_LEN)
#     args = ap.parse_args()

#     device = "cuda" if torch.cuda.is_available() else "cpu"
#     print(f"Device: {device}")
#     print(f"Qdrant: {QDRANT_URL} | collection={COLLECTION}")
#     print(f"Model: {MODEL_NAME} | max_len={args.max_len}")

#     df = load_examples(n=args.n, seed=args.seed)

#     client = connect_qdrant()

#     # Load model once
#     tok = AutoTokenizer.from_pretrained(MODEL_NAME)
#     mdl = AutoModel.from_pretrained(MODEL_NAME).to(device).eval()

#     mentions = df["mention"].tolist()
#     gold = df["concept_id"].tolist()

#     ranks: List[Optional[int]] = []

#     # Process in chunks to avoid CUDA OOM + reduce overhead
#     for i in range(0, len(mentions), args.embed_batch):
#         m_batch = mentions[i:i + args.embed_batch]
#         g_batch = gold[i:i + args.embed_batch]

#         vecs = embed_batch(tok, mdl, m_batch, device, args.max_len)

#         # Qdrant can search in batch: list of vectors
#         # NOTE: don't use SearchRequest(with_vectors=...), your client rejects it.
#         from qdrant_client.models import QueryRequest

#         # Query each vector individually
#         batch_results = []
#         for vec in vecs:
#             result = client.query_points(
#                 collection_name=COLLECTION,
#                 query=vec.tolist(),
#                 limit=args.topN_terms,
#                 with_payload=True,
#             )
#             # Handle different response formats (list of tuples vs ScoredPoint objects)
#             if hasattr(result, 'points'):
#                 batch_results.append(result.points)
#             elif isinstance(result, list):
#                 batch_results.append(result)
#             else:
#                 batch_results.append([result])


#         for hits, gold_cid in zip(batch_results, g_batch):
#             cands = collapse_hits_to_concepts(hits, args.topK_concepts)
#             r = None
#             for idx, cid in enumerate(cands, start=1):
#                 if cid == gold_cid:
#                     r = idx
#                     break
#             ranks.append(r)

#         if (i // args.embed_batch) % 10 == 0 or (i + args.embed_batch >= len(mentions)):
#             done = min(i + args.embed_batch, len(mentions))
#             pct = 100 * done / len(mentions)
#             print(f"Processed {done:,}/{len(mentions):,} ({pct:.1f}%)")

#         # free GPU cache occasionally (helps with fragmentation)
#         if device == "cuda" and (i // args.embed_batch) % 200 == 0:
#             torch.cuda.empty_cache()

#     # Metrics
#     Ks = [1, 5, 10, 20, 50, 100, 5000]
#     print("\nRecall@K (concept collapsed):")
#     for k in Ks:
#         print(f"  Recall@{k}: {recall_at_k(ranks, k):.4f}")

#     miss = sum(1 for r in ranks if r is None)
#     print(f"\nMisses (not in top-{args.topK_concepts}): {miss}/{len(ranks)}")


# if __name__ == "__main__":
#     main()

#python research/scripts/concept_mapping/cm_no_surfaceforms/eval_qdrant.py
#python research/scripts/concept_mapping/cm_no_surfaceforms/eval_qdrant.py --n 2000

# python research/scripts/concept_mapping/cm_no_surfaceforms/query_qdrant.py --n 100


#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from collections import defaultdict
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from qdrant_client import QdrantClient
from transformers import AutoTokenizer, AutoModel

# -----------------------------
# CONFIG
# -----------------------------
NOTES_PATH = Path("research/data/mimic-iv_notes_training_set.csv")
ANN_PATH   = Path("research/data/train_annotations.csv")

QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY")
COLLECTION = os.environ.get("QDRANT_COLLECTION", "snomed_terms_sapbert")

MODEL_NAME = os.environ.get("SAPBERT_MODEL", "cambridgeltl/SapBERT-from-PubMedBERT-fulltext")
MAX_LEN = int(os.environ.get("MAX_LEN", "64"))

# -----------------------------
# QDRANT
# -----------------------------
def connect_qdrant() -> QdrantClient:
    if QDRANT_API_KEY:
        return QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=180)
    return QdrantClient(url=QDRANT_URL, timeout=180)


# -----------------------------
# EMBEDDING
# -----------------------------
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


# -----------------------------
# DATA
# -----------------------------
def load_examples(n: Optional[int] = None, seed: int = 0) -> pd.DataFrame:
    notes = pd.read_csv(NOTES_PATH)
    ann = pd.read_csv(ANN_PATH)

    note_text = dict(zip(notes["note_id"], notes["text"]))

    def extract(row):
        txt = note_text.get(row["note_id"], "")
        try:
            return txt[int(row["start"]):int(row["end"])]
        except Exception:
            return ""

    ann["mention"] = ann.apply(extract, axis=1).astype(str).str.strip()
    ann["concept_id"] = ann["concept_id"].astype(str)

    ann = ann[ann["mention"] != ""].reset_index(drop=True)

    total = len(ann)
    if n is not None:
        ann = ann.sample(n, random_state=seed).reset_index(drop=True)

    print(f"Examples: {len(ann):,} (from {total:,})")
    return ann


# -----------------------------
# COLLAPSE: term hits -> concept candidates
# -----------------------------
def collapse_hits_to_concepts(hits, topK_concepts: int) -> List[str]:
    """
    hits: list of qdrant scored points (term-level points or tuples)
    returns: ranked concept_id list
    """
    best: Dict[str, float] = {}
    for h in hits:
        # Handle tuple format: (ScoredPoint, score) or just ScoredPoint
        if isinstance(h, tuple):
            point, score = h
            p = point.payload if hasattr(point, 'payload') else {}
            s = float(score)
        else:
            # Handle ScoredPoint object
            p = h.payload if hasattr(h, 'payload') else {}
            s = float(h.score) if hasattr(h, 'score') else 0.0
        
        cid = p.get("concept_id") if isinstance(p, dict) else None
        if not cid:
            continue
        
        if (cid not in best) or (s > best[cid]):
            best[cid] = s

    ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)[:topK_concepts]
    return [cid for cid, _ in ranked]


# -----------------------------
# EVAL
# -----------------------------
def recall_at_k(ranks: List[Optional[int]], k: int) -> float:
    # rank is 1-based; None = miss
    hits = 0
    for r in ranks:
        if r is not None and r <= k:
            hits += 1
    return hits / len(ranks) if ranks else 0.0


def main():
    ap = argparse.ArgumentParser(description="Evaluate candidate generation from Qdrant index (mention-only).")
    ap.add_argument("--n", type=int, default=None, help="Evaluate on N examples (default: ALL).")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--embed-batch", type=int, default=64, help="Batch size for GPU embedding.")
    ap.add_argument("--qdrant-batch", type=int, default=64, help="Batch size for Qdrant search_batch.")
    ap.add_argument("--topN_terms", type=int, default=100, help="Retrieve top-N term points from Qdrant per query.")
    ap.add_argument("--topK_concepts", type=int, default=50, help="Collapse to top-K concept candidates.")
    ap.add_argument("--max-len", type=int, default=MAX_LEN)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Qdrant: {QDRANT_URL} | collection={COLLECTION}")
    print(f"Model: {MODEL_NAME} | max_len={args.max_len}")

    df = load_examples(n=args.n, seed=args.seed)

    client = connect_qdrant()

    # Load model once
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    mdl = AutoModel.from_pretrained(MODEL_NAME).to(device).eval()

    mentions = df["mention"].tolist()
    gold = df["concept_id"].tolist()

    ranks: List[Optional[int]] = []

    # Process in chunks to avoid CUDA OOM + reduce overhead
    for i in range(0, len(mentions), args.embed_batch):
        m_batch = mentions[i:i + args.embed_batch]
        g_batch = gold[i:i + args.embed_batch]

        vecs = embed_batch(tok, mdl, m_batch, device, args.max_len)

        # Qdrant can search in batch: list of vectors
        # NOTE: don't use SearchRequest(with_vectors=...), your client rejects it.
        from qdrant_client.models import QueryRequest

        # Query each vector individually
        batch_results = []
        for vec in vecs:
            result = client.query_points(
                collection_name=COLLECTION,
                query=vec.tolist(),
                limit=args.topN_terms,
                with_payload=True,
            )
            # Handle different response formats (list of tuples vs ScoredPoint objects)
            if hasattr(result, 'points'):
                batch_results.append(result.points)
            elif isinstance(result, list):
                batch_results.append(result)
            else:
                batch_results.append([result])


        for hits, gold_cid in zip(batch_results, g_batch):
            cands = collapse_hits_to_concepts(hits, args.topK_concepts)
            r = None
            for idx, cid in enumerate(cands, start=1):
                if cid == gold_cid:
                    r = idx
                    break
            ranks.append(r)

        if (i // args.embed_batch) % 10 == 0 or (i + args.embed_batch >= len(mentions)):
            done = min(i + args.embed_batch, len(mentions))
            pct = 100 * done / len(mentions)
            print(f"Processed {done:,}/{len(mentions):,} ({pct:.1f}%)")

        # free GPU cache occasionally (helps with fragmentation)
        if device == "cuda" and (i // args.embed_batch) % 200 == 0:
            torch.cuda.empty_cache()

    # Metrics
    Ks = [1, 5, 10, 20, 50]
    print("\nRecall@K (concept collapsed):")
    for k in Ks:
        print(f"  Recall@{k}: {recall_at_k(ranks, k):.4f}")

    miss = sum(1 for r in ranks if r is None)
    print(f"\nMisses (not in top-{args.topK_concepts}): {miss}/{len(ranks)}")

    # ========================================================================
    # DETAILED ANALYSIS OF MISSED CONCEPTS
    # ========================================================================
    print("\n" + "="*80)
    print("DETAILED ANALYSIS OF MISSED CONCEPTS")
    print("="*80)
    
    # Collect all missed gold concept IDs
    missed_concepts = []
    for rank, gold_cid in zip(ranks, gold):
        if rank is None:  # Miss
            missed_concepts.append(gold_cid)
    
    unique_missed = sorted(set(missed_concepts))
    print(f"\nUnique concepts that were missed: {len(unique_missed)}")
    print(f"Total miss instances: {len(missed_concepts)}")
    
    # For each unique missed concept, check if it exists in Qdrant
    print(f"\n{'='*80}")
    print(f"Checking each missed concept in Qdrant...")
    print(f"{'='*80}\n")
    
    exists_in_qdrant = 0
    not_in_qdrant = 0
    
    for i, cid in enumerate(unique_missed, 1):
        miss_count = missed_concepts.count(cid)
        
        # Query Qdrant for this concept
        try:
            result = client.scroll(
                collection_name=COLLECTION,
                scroll_filter={"must": [{"key": "concept_id", "match": {"value": cid}}]},
                limit=10,
                with_payload=True,
            )
            points = result[0]
            
            if len(points) > 0:
                exists_in_qdrant += 1
                status = "EXISTS"
                print(f"[{i}/{len(unique_missed)}] Concept {cid} - {status} in Qdrant")
                print(f"  Missed {miss_count}x in evaluation")
                print(f"  Terms in Qdrant: {len(points)}")
                print(f"  Sample terms:")
                for p in points[:5]:
                    payload = p.payload if hasattr(p, 'payload') else {}
                    term = payload.get('term', 'N/A')
                    desc_type = payload.get('desc_type_id', 'N/A')
                    print(f"    - '{term}' (type: {desc_type})")
            else:
                not_in_qdrant += 1
                status = "NOT FOUND"
                print(f"[{i}/{len(unique_missed)}] Concept {cid} - {status} in Qdrant")
                print(f"  Missed {miss_count}x in evaluation")
                print(f"  ⚠️ This concept is NOT indexed in Qdrant!")
                
        except Exception as e:
            print(f"[{i}/{len(unique_missed)}] Concept {cid} - ERROR: {e}")
            not_in_qdrant += 1
        
        print()
    
    print(f"{'='*80}")
    print(f"SUMMARY OF MISSED CONCEPTS")
    print(f"{'='*80}")
    print(f"Total unique missed concepts: {len(unique_missed)}")
    print(f"  Exist in Qdrant but not retrieved: {exists_in_qdrant} ({100*exists_in_qdrant/len(unique_missed):.1f}%)")
    print(f"  Not found in Qdrant at all: {not_in_qdrant} ({100*not_in_qdrant/len(unique_missed):.1f}%)")
    print(f"\nInterpretation:")
    print(f"  - {exists_in_qdrant} concepts: Embedding similarity too low (retrieval failure)")
    print(f"  - {not_in_qdrant} concepts: Deprecated/missing from SNOMED index")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()

#python research/scripts/concept_mapping/cm_no_surfaceforms/eval_qdrant.py
#python research/scripts/concept_mapping/cm_no_surfaceforms/eval_qdrant.py --n 2000

# python research/scripts/concept_mapping/cm_no_surfaceforms/query_qdrant.py --n 100