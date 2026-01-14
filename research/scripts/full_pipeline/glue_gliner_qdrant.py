#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import re
import json
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
from qdrant_client import QdrantClient
from qdrant_client.models import SearchParams

from gliner import GLiNER

# -----------------------------
# CONFIG
# -----------------------------
NOTES_PATH = Path(os.environ.get("NOTES_PATH", "research/data/mimic-iv_notes_test_set.csv"))
OUT_PATH   = Path(os.environ.get("OUT_PATH", "research/results/concept_mapping/pred_linked.csv"))
STAGE1_OUT_PATH = Path(os.environ.get("STAGE1_OUT_PATH", "research/results/gliner_model_output/mentions_test.csv"))


GLINER_MODEL_DIR = os.environ.get("GLINER_MODEL_DIR", "research/models/gliner_model_output/final_model")
ENTITY_TYPES_PATH = os.environ.get("ENTITY_TYPES_PATH", str(Path(GLINER_MODEL_DIR) / "entity_types.json"))
GLINER_THRESHOLD = float(os.environ.get("GLINER_THRESHOLD", "0.5"))

QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY")
COLLECTION = os.environ.get("QDRANT_COLLECTION", "snomed_terms_sapbert")

SAPBERT_MODEL = os.environ.get("SAPBERT_MODEL", "cambridgeltl/SapBERT-from-PubMedBERT-fulltext")
MAX_LEN = max(1, int(os.environ.get("MAX_LEN", "64")))
TOPN_TERMS = int(os.environ.get("TOPN_TERMS", "200"))
TOPK_CONCEPTS = int(os.environ.get("TOPK_CONCEPTS", "20"))

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------------
# QDRANT + EMBEDDING
# -----------------------------
def connect_qdrant() -> QdrantClient:
    if QDRANT_API_KEY:
        return QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=180)
    return QdrantClient(url=QDRANT_URL, timeout=180)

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

def collapse_hits_to_concepts(hits, topK_concepts: int) -> List[str]:
    best: Dict[str, float] = {}
    for h in hits:
        p = getattr(h, "payload", None) or {}
        s = float(getattr(h, "score", 0.0))
        cid = p.get("concept_id") if isinstance(p, dict) else None
        if not cid:
            continue
        if (cid not in best) or (s > best[cid]):
            best[cid] = s
    ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)[:topK_concepts]
    return [cid for cid, _ in ranked]

# -----------------------------
# SMALL HELPERS
# -----------------------------

def tokenize_with_offsets(text: str):
    tokens = []
    offsets = []
    i, n = 0, len(text)

    while i < n:
        while i < n and text[i].isspace():
            i += 1
        if i >= n:
            break
        start = i
        while i < n and not text[i].isspace():
            i += 1
        end = i
        tokens.append(text[start:end])
        offsets.append((start, end))
    return tokens, offsets

_ws_re = re.compile(r"\s+")
def normalize_mention(m: str) -> str:
    m = m.strip()
    m = _ws_re.sub(" ", m)
    return m


def is_token_boundary_span(st: int, en: int, starts_set, ends_set):
    return st in starts_set and en in ends_set


def closest_token_boundary_span(text: str, st: int, en: int, offsets, window_chars: int = 50):
    """
    Find the token span (token_i start -> token_j end) within a small char window
    that best matches the current (st,en). Returns (new_st,new_en) or None.
    """
    n = len(offsets)
    if n == 0:
        return None

    # candidate tokens whose offsets intersect local window around st/en
    left = st - window_chars
    right = en + window_chars

    cand_idxs = [i for i, (ts, te) in enumerate(offsets) if te > left and ts < right]
    if not cand_idxs:
        return None

    best = None
    best_cost = 10**18

    # keep it cheap: only consider spans up to, say, 12 tokens wide
    for i in cand_idxs:
        for j in cand_idxs:
            if j < i:
                continue
            if (j - i) > 12:
                continue
            new_st = offsets[i][0]
            new_en = offsets[j][1]

            # cost = boundary distance + mild penalty for length blow-up
            cost = abs(new_st - st) + abs(new_en - en) + 0.05 * abs((new_en - new_st) - (en - st))
            if cost < best_cost:
                best_cost = cost
                best = (new_st, new_en)

    return best


def prune_overlapping_spans(preds: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Greedy non-overlap pruning using:
      - higher score
      - longer span
      - earlier start
    """
    def key(p):
        s = float(p.get("score", 0.0))
        st = int(p["start"]); en = int(p["end"])
        return (-s, -(en - st), st)

    preds = sorted(preds, key=key)
    chosen = []
    occupied = set()
    for p in preds:
        st = int(p["start"]); en = int(p["end"])  # end exclusive
        if st >= en:
            continue
        if any(i in occupied for i in range(st, en)):
            continue
        chosen.append(p)
        for i in range(st, en):
            occupied.add(i)
    chosen.sort(key=lambda p: (int(p["start"]), int(p["end"])))
    return chosen

def chunk_text_char_windows(text: str, max_chars: int = 8000, overlap: int = 800) -> List[tuple[int,int,str]]:
    """
    Returns list of (chunk_start, chunk_end, chunk_text).
    Choose max_chars so GLiNER doesn't truncate internally.
    """
    n = len(text)
    out = []
    step = max_chars - overlap
    s = 0
    while s < n:
        e = min(s + max_chars, n)
        out.append((s, e, text[s:e]))
        if e == n:
            break
        s += step
    return out

TRAIL_PUNCT = set(".,;:!?)]}>\"'")  # adjust if your gold includes some of these
LEAD_PUNCT  = set("([<{\"'")        # optional



def snap_span(text: str, st: int, en: int) -> tuple[int, int, str]:
    """
    Align offsets with the actual surface form:
    - trims leading/trailing whitespace
    - (optionally) trims leading/trailing punctuation
    Returns (new_start, new_end, raw_mention).
    """
    if st >= en:
        return st, en, ""

    # trim leading whitespace
    while st < en and text[st].isspace():
        st += 1
    # trim trailing whitespace
    while en > st and text[en - 1].isspace():
        en -= 1

    # optional: trim leading punct (if your gold excludes it)
    while st < en and text[st] in LEAD_PUNCT:
        st += 1
        while st < en and text[st].isspace():
            st += 1

    # trim trailing punct (common source of +2/+3 end drift)
    while en > st and text[en - 1] in TRAIL_PUNCT:
        en -= 1
        while en > st and text[en - 1].isspace():
            en -= 1

    return st, en, text[st:en]

def is_mid_word(text: str, st: int, en: int) -> bool:
    # start inside an alnum run
    if 0 < st < len(text) and text[st-1].isalnum() and text[st].isalnum():
        return True
    # end inside an alnum run
    if 0 < en < len(text) and text[en-1].isalnum() and text[en].isalnum():
        return True
    return False

def char_bigram_jaccard(a: str, b: str) -> float:
    a = normalize_mention(a).lower()
    b = normalize_mention(b).lower()
    if not a or not b:
        return 0.0
    A = {a[i:i+2] for i in range(len(a)-1)} if len(a) > 1 else {a}
    B = {b[i:i+2] for i in range(len(b)-1)} if len(b) > 1 else {b}
    return len(A & B) / max(1, len(A | B))


def run_stage1(notes: pd.DataFrame, gliner, labels) -> pd.DataFrame:
    rows = []

    for _, r in notes.iterrows():
        note_id = str(r["note_id"])
        text = r["text"]
        if not isinstance(text, str) or not text.strip():
            continue

        all_preds = []
        # tokens, offsets = tokenize_with_offsets(text)

        for c_start, _, c_text in chunk_text_char_windows(text):
            preds_chunk = gliner.predict_entities(
                c_text, labels=labels, threshold=GLINER_THRESHOLD
            )
            for p in preds_chunk:
                st = int(p["start"]) + c_start
                en = int(p["end"]) + c_start
                st, en, _ = snap_span(text, st, en)
                if st < en:
                    all_preds.append({**p, "start": st, "end": en})

        preds = prune_overlapping_spans(all_preds)

        for p in preds:
            st, en = p["start"], p["end"]
            rows.append({
                "note_id": note_id,
                "start": st,
                "end": en,
                "mention": normalize_mention(text[st:en]),
                "graph_type": p["label"],
                "mention_score": p.get("score", 0.0),
            })

    return pd.DataFrame(rows)


def run_stage2(mentions, client, tok, mdl) -> pd.DataFrame:
    rows = []

    mentions_grouped = mentions.groupby("note_id")

    for note_id, df in mentions_grouped:
        texts = df["mention"].tolist()
        vecs = embed_batch(tok, mdl, texts, DEVICE, MAX_LEN)

        for (_, r), vec in zip(df.iterrows(), vecs):
            hits = client.query_points(
                collection_name=COLLECTION,
                query=vec.tolist(),
                limit=TOPN_TERMS,
                with_payload=True,
            ).points
            cands = collapse_hits_to_concepts(hits, TOPK_CONCEPTS)

            rows.append({
                **r.to_dict(),
                "concept_id": cands[0] if cands else None,
                "concept_candidates": "|".join(cands),
            })

    return pd.DataFrame(rows)




# -----------------------------
# MAIN PIPELINE
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        choices=["stage1", "stage2", "full"],
        default="full",
        help="Which pipeline stages to run"
    )
    ap.add_argument("--mentions_csv", default=None,
                    help="Input mentions CSV (required for stage2)")
    ap.add_argument("--out_csv", default=None)
    args = ap.parse_args()

    print(f"Device: {DEVICE}")

    notes = pd.read_csv(NOTES_PATH)
    assert "note_id" in notes.columns and "text" in notes.columns

    # Stage 1: GLiNER
    gliner = None
    if args.mode in ("stage1", "full"):
        gliner = GLiNER.from_pretrained(GLINER_MODEL_DIR)
        gliner.eval()
        assert gliner is not None, "GLiNER failed to load"
        if DEVICE == "cuda":
            gliner.to("cuda")


    with open(ENTITY_TYPES_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)

    # Stage 2: SapBERT + Qdrant
    client = tok = mdl = None
    if args.mode in ("stage2", "full"):
        client = connect_qdrant()
        tok = AutoTokenizer.from_pretrained(SAPBERT_MODEL)
        mdl = AutoModel.from_pretrained(SAPBERT_MODEL).to(DEVICE).eval()
        assert client is not None and tok is not None and mdl is not None
        


    if args.mode == "stage1":
        out = run_stage1(notes, gliner, labels)


    elif args.mode == "stage2":
        if not args.mentions_csv:
            raise ValueError("--mentions_csv is required for stage2")
        mentions = pd.read_csv(args.mentions_csv)
        out = run_stage2(mentions, client, tok, mdl)

    else:  # full
        mentions = run_stage1(notes, gliner, labels)
        out = run_stage2(mentions, client, tok, mdl)

    # rows = []

    # for _, r in notes.iterrows():
    #     note_id = str(r["note_id"])
    #     text = r["text"]
    #     if not isinstance(text, str) or not text.strip():
    #         continue

    #     # ---- Stage 1: detect mentions with chunking (char offsets)
    #     all_preds: List[Dict[str, Any]] = []

    #     # compute token offsets once per note
    #     tokens, offsets = tokenize_with_offsets(text)

    #     for c_start, c_end, c_text in chunk_text_char_windows(text, max_chars=8000, overlap=800):
    #         preds_chunk = gliner.predict_entities(c_text, labels=labels, threshold=GLINER_THRESHOLD)
    


    #         for p in preds_chunk:
    #             if "start" not in p or "end" not in p:
    #                 continue

    #             st = int(p["start"]) + c_start
    #             en = int(p["end"]) + c_start  # end exclusive

    #             # 1) snap whitespace/punct and update offsets
    #             orig_st, orig_en = st, en
    #             st, en, raw = snap_span(text, st, en)
    #             did_snap = (st != orig_st) or (en != orig_en)

    #             if st >= en:
    #                 continue


    #             did_realign = False
    #             orig_raw = raw

    #             if offsets and is_mid_word(text, st, en):
    #                 fixed = closest_token_boundary_span(text, st, en, offsets, window_chars=50)
    #                 if fixed is not None:
    #                     st2, en2 = fixed
    #                     st2, en2, raw2 = snap_span(text, st2, en2)
    #                     if st2 < en2 and (en2 - st2) <= 2.0 * (en - st):
    #                         if char_bigram_jaccard(orig_raw, raw2) >= 0.6:
    #                             st, en, raw = st2, en2, raw2
    # #                             did_realign = True



    #             p2 = dict(p)
    #             p2["start"] = st
    #             p2["end"] = en
    #             p2["did_snap"] = did_snap
    #             p2["did_realign"] = did_realign

    #             all_preds.append(p2)




        # # prune overlaps across the whole note (important because of chunk overlap)
        # preds = prune_overlapping_spans(all_preds)

        # if not preds:
        #     continue


        # # collect mentions for batch embedding
        # mentions = []
        # meta = []
        # for p in preds:
        #     st = int(p["start"]); en = int(p["end"])
        #     raw = text[st:en]                 # offsets already snapped
        #     mention = normalize_mention(raw)  #  normalize for embedding

        #     if not mention:
        #         continue
        #     mentions.append(mention)
        #     meta.append((p, mention))

        # if not mentions:
        #     continue

        # # ---- Stage 2: embed mention strings + query qdrant
        # vecs = embed_batch(tok, mdl, mentions, DEVICE, MAX_LEN)

        # # for (p, mention), vec in zip(meta, vecs):
        # #     result = client.query_points(
        # #         collection_name=COLLECTION,
        # #         query=vec.tolist(),
        # #         limit=TOPN_TERMS,
        # #         with_payload=True,
        # #         search_params=SearchParams(hnsw_ef=256, exact=True),
        # #     )
        # #     hits = result.points if hasattr(result, "points") else result
        # #     cands = collapse_hits_to_concepts(hits, TOPK_CONCEPTS)
        # #     top1 = cands[0] if cands else None

        # #     rows.append({
        # #         "note_id": note_id,
        # #         "start": int(p["start"]),
        # #         "end": int(p["end"]),              # end exclusive
        # #         "mention": mention,
        # #         "graph_type": str(p["label"]),
        # #         "mention_score": float(p.get("score", 0.0)),
        # #         "concept_id": top1,
        # #         "concept_candidates": "|".join(cands), 
        # #         "did_snap": bool(p.get("did_snap", False)),
        # #         "did_realign": bool(p.get("did_realign", False)), # optional
        # #     })



    if args.out_csv:
        out_path = Path(args.out_csv)
    else:
        if args.mode == "stage1":
            out_path = STAGE1_OUT_PATH
        else:
            out_path = OUT_PATH

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f"Wrote: {out_path} rows={len(out):,}")

if __name__ == "__main__":
    main()


# export QDRANT_URL="http://localhost:6333"
# export QDRANT_COLLECTION="snomed_terms_sapbert_augmented_v3"

# export SAPBERT_MODEL="cambridgeltl/SapBERT-from-PubMedBERT-fulltext"

# export GLINER_MODEL_DIR="research/models/gliner_model_output/final_model"
# export ENTITY_TYPES_PATH="research/data/gliner_data/entity_types.json"

# export NOTES_PATH="research/data/mimic-iv_notes_test_set.csv"
# export OUT_PATH="research/results/concept_mapping/predictions_linked_2.csv"

# export TOPN_TERMS=2000
# export TOPK_CONCEPTS=500
# export MAX_LEN=64
# export GLINER_THRESHOLD=0.5
# python research/scripts/full_pipeline/glue_gliner_qdrant.py


# NOTES_PATH=research/data/mimic-iv_notes_training_set.csv \
# python research/scripts/full_pipeline/glue_gliner_qdrant.py \
#   --mode stage1 \
#   --out_csv research/results/gliner_model_output/mentions_train.csv
