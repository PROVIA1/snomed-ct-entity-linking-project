#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Tuple, Any, Optional, Dict, Any as AnyType

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from transformers import AutoModel, AutoTokenizer


# -----------------------------
# CONFIG
# -----------------------------

TERMS_PARQUET = Path("research/data/snomedgraph/terms.parquet")
TERMS_CSV_FALLBACK = Path("research/data/snomedgraph/terms.csv")
AUGMENTED_TERMS_PARQUET = Path(
    "research/data/snomedgraph/terms_with_mentions.parquet"
)


# Training data (mentions)
TRAIN_ANN_PATH = Path(os.environ.get("TRAIN_ANN_PATH", "research/data/train_annotations_cleaned.csv"))
TRAIN_NOTES_PATH = Path(os.environ.get("TRAIN_NOTES_PATH", "research/data/mimic-iv_notes_training_set.csv"))

QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY")


COLLECTION = os.environ.get("QDRANT_COLLECTION", "snomed_terms_sapbert_plus_mentions")

MODEL_NAME = os.environ.get("SAPBERT_MODEL", "cambridgeltl/SapBERT-from-PubMedBERT-fulltext")
MAX_LEN = int(os.environ.get("MAX_LEN", "128"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "256"))
LOG_EVERY_BATCHES = int(os.environ.get("LOG_EVERY_BATCHES", "200"))

CREATE_PAYLOAD_INDEXES = True

# ID scheme: "hash64" (fast) or "uuid" (no collision concern)
ID_SCHEME = os.environ.get("ID_SCHEME", "hash64").lower()
assert ID_SCHEME in ("hash64", "uuid")

# State is isolated per collection so the two versions never fight
STATE_DIR = Path(f"research/data/snomedgraph/qdrant_state__{COLLECTION}")
STATE_DIR.mkdir(parents=True, exist_ok=True)
PROGRESS_PATH = STATE_DIR / "progress.json"
META_PATH = STATE_DIR / "meta.json"


# -----------------------------
# DATA CLASSES
# -----------------------------

@dataclass
class Progress:
    terms_path: str
    total_rows: int
    next_offset: int
    started_at_unix: int
    updated_at_unix: int
    run_signature: Dict[str, str]


@dataclass
class Meta:
    collection: str
    qdrant_url: str
    model_name: str
    vector_size: int
    distance: str
    batch_size: int
    max_len: int
    device: str
    id_scheme: str
    run_signature: Dict[str, str]


# -----------------------------
# HELPERS
# -----------------------------

def load_terms_df() -> Tuple[pd.DataFrame, Path]:
    if TERMS_PARQUET.exists():
        return pd.read_parquet(TERMS_PARQUET), TERMS_PARQUET
    if TERMS_CSV_FALLBACK.exists():
        return pd.read_csv(TERMS_CSV_FALLBACK, dtype=str), TERMS_CSV_FALLBACK
    raise FileNotFoundError(f"Could not find {TERMS_PARQUET} or {TERMS_CSV_FALLBACK}")


def connect_qdrant() -> QdrantClient:
    if QDRANT_API_KEY:
        return QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=180)
    return QdrantClient(url=QDRANT_URL, timeout=180)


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


def file_fingerprint(path: Path) -> str:
    st = path.stat()
    return f"size={st.st_size}|mtime={int(st.st_mtime)}"


def make_run_signature(terms_path: Path) -> Dict[str, str]:
    # Include the mention sources so progress can’t be “reused” incorrectly
    sig = {
        "collection": COLLECTION,
        "model_name": MODEL_NAME,
        "max_len": str(MAX_LEN),
        "id_scheme": ID_SCHEME,
        "terms_fingerprint": file_fingerprint(terms_path),
        "train_ann_fingerprint": file_fingerprint(TRAIN_ANN_PATH) if TRAIN_ANN_PATH.exists() else "missing",
        "train_notes_fingerprint": file_fingerprint(TRAIN_NOTES_PATH) if TRAIN_NOTES_PATH.exists() else "missing",
        "mentions_extractor_version": "v1",
    }
    return sig


def read_progress(terms_path: Path, total_rows: int, run_sig: Dict[str, str]) -> Progress:
    now = int(time.time())
    if PROGRESS_PATH.exists():
        p = json.loads(PROGRESS_PATH.read_text(encoding="utf-8"))

        if p.get("terms_path") != str(terms_path) or int(p.get("total_rows")) != total_rows:
            raise RuntimeError(
                "Progress exists but terms source changed.\n"
                "Delete progress.json to reindex from scratch."
            )

        if p.get("run_signature") != run_sig:
            raise RuntimeError(
                "Progress exists but run signature changed.\n"
                "Delete progress.json to restart cleanly."
            )

        return Progress(
            terms_path=p["terms_path"],
            total_rows=int(p["total_rows"]),
            next_offset=int(p["next_offset"]),
            started_at_unix=int(p.get("started_at_unix", now)),
            updated_at_unix=now,
            run_signature=p["run_signature"],
        )

    return Progress(
        terms_path=str(terms_path),
        total_rows=total_rows,
        next_offset=0,
        started_at_unix=now,
        updated_at_unix=now,
        run_signature=run_sig,
    )


def write_progress(prog: Progress) -> None:
    prog.updated_at_unix = int(time.time())
    PROGRESS_PATH.write_text(json.dumps(asdict(prog), indent=2), encoding="utf-8")


@torch.inference_mode()
def encode_batch(tokenizer, model, texts, device, max_len) -> np.ndarray:
    batch = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    ).to(device)
    out = model(**batch)
    cls = out.last_hidden_state[:, 0]
    emb = F.normalize(cls, p=2, dim=1)
    return emb.detach().cpu().numpy().astype(np.float32)


def _extract_vector_configs(vectors_cfg: AnyType) -> dict:
    if hasattr(vectors_cfg, "size"):
        return {"__default__": vectors_cfg}
    if isinstance(vectors_cfg, dict):
        return vectors_cfg
    return {}


def ensure_collection(client: QdrantClient, vector_size: int) -> None:
    try:
        existing = client.get_collection(COLLECTION)
    except Exception:
        existing = None

    if existing is None:
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )
        print(f"Created collection: {COLLECTION}")
        return

    cfgs = _extract_vector_configs(existing.config.params.vectors)
    if not cfgs:
        print("WARNING: Could not parse existing vectors config; skipping strict validation.")
        return

    for name, cfg in cfgs.items():
        if hasattr(cfg, "size") and cfg.size != vector_size:
            raise RuntimeError(f"Collection {COLLECTION} vector '{name}' size {cfg.size}, expected {vector_size}")
        if hasattr(cfg, "distance") and str(cfg.distance).lower() != "cosine":
            print(f"WARNING: vector '{name}' distance is {cfg.distance}, expected COSINE")


def ensure_payload_indexes(client: QdrantClient) -> None:
    from qdrant_client.models import PayloadSchemaType
    for field in ("concept_id", "desc_type_id", "semantic_tag","source"):
        try:
            client.create_payload_index(
                collection_name=COLLECTION,
                field_name=field,
                field_schema=PayloadSchemaType.KEYWORD,
            )
        except Exception:
            pass


def stable_hash64_id(key: str) -> int:
    h = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, byteorder="big", signed=False)


def stable_uuid_id(key: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


def make_point_id(concept_id: str, term: str, desc_type_id: Optional[str], source: str) -> AnyType:
    # include source so snomed vs mention never collide
    key = f"{source}|{concept_id}|{term}|{desc_type_id or ''}"
    return stable_uuid_id(key) if ID_SCHEME == "uuid" else stable_hash64_id(key)


def _clean_mention(text: str) -> Optional[str]:
    if text is None:
        return None
    s = str(text)
    s = re.sub(r"\s+", " ", s).strip()
    if not s:
        return None
    # drop super-short fragments
    if len(s) < 2:
        return None
    # optional: drop very long spans (often garbage / sections)
    if len(s) > 200:
        return None
    return s


def load_mentions_df() -> pd.DataFrame:
    """
    Build (concept_id, term) rows by slicing note text using [start:end] from annotations.
    Expected columns:
      - train_annotations_cleaned.csv: note_id, start, end, concept_id
      - mimic-iv_notes_training_set.csv: note_id, text
    """
    if not TRAIN_ANN_PATH.exists():
        raise FileNotFoundError(f"Missing TRAIN_ANN_PATH: {TRAIN_ANN_PATH}")
    if not TRAIN_NOTES_PATH.exists():
        raise FileNotFoundError(f"Missing TRAIN_NOTES_PATH: {TRAIN_NOTES_PATH}")

    ann = pd.read_csv(TRAIN_ANN_PATH, dtype={"note_id": str, "concept_id": str})
    notes = pd.read_csv(TRAIN_NOTES_PATH, dtype={"note_id": str, "text": str})

    needed_ann = {"note_id", "start", "end", "concept_id"}
    if not needed_ann.issubset(set(ann.columns)):
        raise ValueError(f"Annotations missing columns. Need {needed_ann}, got {set(ann.columns)}")
    needed_notes = {"note_id", "text"}
    if not needed_notes.issubset(set(notes.columns)):
        raise ValueError(f"Notes missing columns. Need {needed_notes}, got {set(notes.columns)}")

    ann["concept_id"] = ann["concept_id"].apply(norm_optional)
    ann = ann[ann["concept_id"].notna()].copy()

    # Join note text
    merged = ann.merge(notes, on="note_id", how="left", validate="many_to_one")
    merged = merged[merged["text"].notna()].copy()

    # slice mentions
    def _slice(row):
        try:
            s = int(row["start"]); e = int(row["end"])
            txt = row["text"]
            if s < 0 or e <= s or e > len(txt):
                return None
            return txt[s:e]
        except Exception:
            return None

    merged["term"] = merged.apply(_slice, axis=1).apply(_clean_mention)
    merged = merged[merged["term"].notna()].copy()

    # minimal payload fields for traceability
    out = merged[["concept_id", "term"]].copy()
    out["source"] = "train_data"
    out["desc_type_id"] = "surface_form_aug"


    # de-dup to keep size sane (exact duplicates)
    out = out.drop_duplicates(subset=["concept_id", "term"])

    return out


def upsert_batch(client: QdrantClient, vectors: np.ndarray, batch_df: pd.DataFrame) -> int:
    points = []

    for vec, (_, row) in zip(vectors, batch_df.iterrows()):
        concept_id = norm_optional(row["concept_id"])
        term = norm_optional(row["term"])
        if concept_id is None or term is None:
            continue

        desc_type_id = norm_optional(row.get("desc_type_id"))
        source = norm_optional(row.get("source")) or "snomed"

        pid = make_point_id(concept_id, term, desc_type_id, source)

        semantic_tag = norm_optional(row.get("semantic_tag"))
        payload = {"concept_id": concept_id, "term": term, "source": source}
        if semantic_tag is not None:
            payload["semantic_tag"] = semantic_tag
        if desc_type_id is not None:
            payload["desc_type_id"] = desc_type_id



        points.append(PointStruct(id=pid, vector=vec.tolist(), payload=payload))

    if points:
        client.upsert(collection_name=COLLECTION, points=points)
    return len(points)


def main():
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    # ---- SNOMED terms
    df, terms_path = load_terms_df()
    df = df.rename(columns={c: c.strip() for c in df.columns})

    if "concept_id" not in df.columns or "term" not in df.columns:
        raise ValueError("Terms file must contain columns: concept_id, term")

    df["concept_id"] = df["concept_id"].apply(norm_optional)
    df["term"] = df["term"].apply(norm_optional)
    df = df[(df["concept_id"].notna()) & (df["term"].notna())].copy()

    if "desc_type_id" in df.columns:
        df["desc_type_id"] = df["desc_type_id"].apply(norm_optional)

    df["source"] = "snomed"

    # build concept-level table for semantic tag
    concept_tags = (
        df[["concept_id", "semantic_tag"]]
        .dropna(subset=["semantic_tag"])
        .drop_duplicates(subset=["concept_id"])
    )

    # ---- Mentions -> extra synonym rows
    mentions = load_mentions_df()

    # enrich mentions with semantic_tag (many mentions -> one concept tag)
    mentions = mentions.merge(
        concept_tags,
        on="concept_id",
        how="left",
        validate="many_to_one",
)


    # union (no note/span fields)
    all_df = pd.concat(
        [
            df[["concept_id", "term", "desc_type_id","semantic_tag", "source"]],
            mentions[["concept_id", "term", "desc_type_id", "semantic_tag", "source"]],
        ],
        ignore_index=True,
    )


    # deterministic ordering => resume offsets remain meaningful
    sort_cols = ["source", "concept_id", "term", "desc_type_id"]
    all_df = all_df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    total = len(all_df)
    print(f"Loaded SNOMED+mentions rows: {total:,} (snomed={len(df):,}, mentions={len(mentions):,})")

        # -----------------------------
    # SAVE AUGMENTED TERMS
    # -----------------------------
    if not AUGMENTED_TERMS_PARQUET.exists():
        AUGMENTED_TERMS_PARQUET.parent.mkdir(parents=True, exist_ok=True)
        all_df.to_parquet(AUGMENTED_TERMS_PARQUET, index=False)
        print(f"Saved augmented terms to: {AUGMENTED_TERMS_PARQUET}")
    else:
        print(f"Augmented terms parquet already exists: {AUGMENTED_TERMS_PARQUET}")


    run_sig = make_run_signature(terms_path)
    prog = read_progress(terms_path, total, run_sig)
    print(f"Resume offset: {prog.next_offset:,}")
    print(f"State dir: {STATE_DIR}")

    client = connect_qdrant()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    mdl = AutoModel.from_pretrained(MODEL_NAME).to(device).eval()

    # probe vector size
    probe_vec = encode_batch(tok, mdl, [all_df["term"].iloc[0]], device, MAX_LEN)
    vector_size = int(probe_vec.shape[1])

    ensure_collection(client, vector_size)
    if CREATE_PAYLOAD_INDEXES:
        ensure_payload_indexes(client)

    meta = Meta(
        collection=COLLECTION,
        qdrant_url=QDRANT_URL,
        model_name=MODEL_NAME,
        vector_size=vector_size,
        distance="cosine",
        batch_size=BATCH_SIZE,
        max_len=MAX_LEN,
        device=device,
        id_scheme=ID_SCHEME,
        run_signature=run_sig,
    )
    META_PATH.write_text(json.dumps(asdict(meta), indent=2), encoding="utf-8")

    start_time = time.time()
    offset = prog.next_offset
    batch_idx = offset // BATCH_SIZE

    while offset < total:
        end = min(offset + BATCH_SIZE, total)
        batch_df = all_df.iloc[offset:end]

        vecs = encode_batch(tok, mdl, batch_df["term"].tolist(), device, MAX_LEN)
        written = upsert_batch(client, vecs, batch_df)

        prog.next_offset = end
        write_progress(prog)

        batch_idx += 1
        if (batch_idx % LOG_EVERY_BATCHES) == 0 or end == total:
            elapsed = time.time() - start_time
            processed = end
            rate = processed / elapsed if elapsed > 0 else 0.0
            print(
                f"Upserted {processed:,}/{total:,} "
                f"(last batch wrote {written}), elapsed {elapsed/60:.1f} min, avg {rate:.1f} rows/sec"
            )

        offset = end

    print(f"Done. Indexed {total:,} points into collection '{COLLECTION}'.")
    print(f"State saved at: {STATE_DIR}")


if __name__ == "__main__":
    main()

# export QDRANT_COLLECTION=snomed_terms_sapbert_augmented_v2
# python research/scripts/concept_mapping/cm_with_surfaceforms/index_qdrant_snomed_plus_mentions.py


# export QDRANT_COLLECTION=snomed_terms_sapbert_augmented
# export INDEX_VARIANT=augmented
# python research/scripts/concept_mapping/cm_with_surfaceforms/index_qdrant_snomed_plus_mentions.py

# export QDRANT_COLLECTION=snomed_terms_sapbert_augmented_v3
# export INDEX_VARIANT=augmented
# python research/scripts/concept_mapping/cm_with_surfaceforms/index_qdrant_snomed_plus_mentions.py