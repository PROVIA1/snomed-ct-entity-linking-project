#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Tuple, Any, Optional, Dict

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

QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY")
COLLECTION = os.environ.get("QDRANT_COLLECTION", "snomed_terms_sapbert")

STATE_DIR = Path(f"research/data/snomedgraph/qdrant_state__{COLLECTION}")
STATE_DIR.mkdir(parents=True, exist_ok=True)
PROGRESS_PATH = STATE_DIR / "progress.json"
META_PATH = STATE_DIR / "meta.json"

MODEL_NAME = os.environ.get("SAPBERT_MODEL", "cambridgeltl/SapBERT-from-PubMedBERT-fulltext")
MAX_LEN = int(os.environ.get("MAX_LEN", "128"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "256"))
LOG_EVERY_BATCHES = int(os.environ.get("LOG_EVERY_BATCHES", "200"))

CREATE_PAYLOAD_INDEXES = True

# ID scheme: "hash64" (fast) or "uuid" (no collision concern)
ID_SCHEME = os.environ.get("ID_SCHEME", "hash64").lower()
assert ID_SCHEME in ("hash64", "uuid")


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
    return {
        "collection": COLLECTION,
        "model_name": MODEL_NAME,
        "max_len": str(MAX_LEN),
        "id_scheme": ID_SCHEME,
        "terms_fingerprint": file_fingerprint(terms_path),
    }


def read_progress(terms_path: Path, total_rows: int, run_sig: Dict[str, str]) -> Progress:
    now = int(time.time())
    if PROGRESS_PATH.exists():
        p = json.loads(PROGRESS_PATH.read_text(encoding="utf-8"))

        # total_rows is AFTER cleaning/sorting
        if p.get("terms_path") != str(terms_path) or int(p.get("total_rows")) != total_rows:
            raise RuntimeError(
                "Progress exists but terms source changed.\n"
                "Note: total_rows is counted after cleaning (dropping empty/NaN rows) + sorting.\n"
                "Delete progress.json to reindex from scratch."
            )

        if p.get("run_signature") != run_sig:
            raise RuntimeError(
                "Progress exists but run signature changed (collection/model/max_len/id_scheme/terms file changed).\n"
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


def _extract_vector_configs(vectors_cfg: Any) -> dict:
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
    for field in ("concept_id", "desc_type_id"):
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


def make_point_id(concept_id: str, term: str, desc_type_id: Optional[str]) -> Any:
    key = f"{concept_id}|{term}|{desc_type_id or ''}"
    return stable_uuid_id(key) if ID_SCHEME == "uuid" else stable_hash64_id(key)


def upsert_batch(client: QdrantClient, vectors: np.ndarray, batch_df: pd.DataFrame) -> int:
    has_desc = "desc_type_id" in batch_df.columns
    points = []

    for vec, (_, row) in zip(vectors, batch_df.iterrows()):
        concept_id = norm_optional(row["concept_id"])
        term = norm_optional(row["term"])
        if concept_id is None or term is None:
            continue

        desc_type_id = norm_optional(row["desc_type_id"]) if has_desc else None

        pid = make_point_id(concept_id, term, desc_type_id)

        semantic_tag = norm_optional(row.get("semantic_tag"))

        payload = {"concept_id": concept_id, "term": term}

        if semantic_tag is not None:
            payload["semantic_tag"] = semantic_tag

        if has_desc and desc_type_id is not None:
            payload["desc_type_id"] = desc_type_id


        points.append(PointStruct(id=pid, vector=vec.tolist(), payload=payload))

    if points:
        client.upsert(collection_name=COLLECTION, points=points)
    return len(points)


def main():
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    df, terms_path = load_terms_df()
    df = df.rename(columns={c: c.strip() for c in df.columns})

    if "concept_id" not in df.columns or "term" not in df.columns:
        raise ValueError("Terms file must contain columns: concept_id, term")

    # Normalize core fields + drop bad rows deterministically
    df["concept_id"] = df["concept_id"].apply(norm_optional)
    df["term"] = df["term"].apply(norm_optional)

    df = df[(df["concept_id"].notna()) & (df["term"].notna())]

    sort_cols = ["concept_id", "term"]
    if "desc_type_id" in df.columns:
        df["desc_type_id"] = df["desc_type_id"].apply(norm_optional)
        sort_cols.append("desc_type_id")

    # Deterministic ordering => offset-resume meaningful
    df = df.sort_values(sort_cols, kind="mergesort")

    total = len(df)
    print(f"Loaded cleaned terms: {total:,} from {terms_path}")

    run_sig = make_run_signature(terms_path)
    prog = read_progress(terms_path, total, run_sig)
    print(f"Resume offset: {prog.next_offset:,}")

    client = connect_qdrant()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    mdl = AutoModel.from_pretrained(MODEL_NAME).to(device).eval()

    # Probe vector size safely
    probe_vec = encode_batch(tok, mdl, [df["term"].iloc[0]], device, MAX_LEN)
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
        batch_df = df.iloc[offset:end]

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

    
#python research/scripts/concept_mapping/index_qdrant_snomed.py


##docker settings

# sudo apt update
# sudo apt install -y docker.io
# sudo systemctl enable --now docker
# sudo usermod -aG docker $USER

# then log out and in or newgrp docker

#test docker run --rm hello-world
#run groups output looks ----adm cdrom sudo docker...

##start qdrant 
#from the project root
# mkdir -p qdrant_storage

# docker run -d --name qdrant \
#   -p 6333:6333 -p 6334:6334 \
#   -v "$(pwd)/qdrant_storage:/qdrant/storage" \
#   qdrant/qdrant

#confirm qdrant is runing curl -sS http://localhost:6333/ | head
#you should see something like {"title":"qdrant - vector search engine", ...}
# restrat the indexer again   python research/scripts/concept_mapping/index_qdrant.py







