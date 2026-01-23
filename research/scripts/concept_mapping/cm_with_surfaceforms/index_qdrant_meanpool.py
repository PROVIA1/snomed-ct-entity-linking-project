#!/usr/bin/env python3
# Dense-only index using mean pooling (no BM25 sparse vectors)
# export QDRANT_COLLECTION=snomed_terms_sapbert_meanpool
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
from qdrant_client.models import (
    Distance,
    PointStruct,
    VectorParams,
)
from transformers import AutoModel, AutoTokenizer


TERMS_PARQUET = Path("research/data/snomedgraph/terms.parquet")
AUGMENTED_TERMS_PARQUET = Path(
    "research/data/snomedgraph/terms_with_mention_indexed_output_meanpool.parquet"
)

TRAIN_ANN_PATH = Path(os.environ.get("TRAIN_ANN_PATH", "research/data/train_annotations_cleaned.csv"))
TRAIN_NOTES_PATH = Path(os.environ.get("TRAIN_NOTES_PATH", "research/data/mimic-iv_notes_training_set.csv"))

# Athena/OMOP vocabulary for extra synonyms
ATHENA_DIR = Path(os.environ.get("ATHENA_DIR", "research/data/athena"))
ATHENA_CONCEPT_PATH = ATHENA_DIR / "CONCEPT.csv"
ATHENA_RELATIONSHIP_PATH = ATHENA_DIR / "CONCEPT_RELATIONSHIP.csv"

# Vocabularies to exclude (already have or not descriptive)
INVALID_VOCABS = (
    "SNOMED",       # Already have these
    "CAP",          # College of American Pathologists
    "CPT4",         # Procedure codes (not descriptive names)
    "MedDRA",       # Adverse event terms (different domain)
    "Gemscript",    # UK drug codes
    "ICD10CN",      # Chinese ICD
    "ICD10GM",      # German ICD
    "ICD9ProcCN",   # Chinese procedure codes
    "OPS",          # German procedure codes
)

QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY")

COLLECTION = os.environ.get("QDRANT_COLLECTION", "snomed_terms_sapbert_meanpool")

MODEL_NAME = os.environ.get("SAPBERT_MODEL", "cambridgeltl/SapBERT-from-PubMedBERT-fulltext")
MAX_LEN = int(os.environ.get("MAX_LEN", "128"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "256"))
LOG_EVERY_BATCHES = int(os.environ.get("LOG_EVERY_BATCHES", "200"))

CREATE_PAYLOAD_INDEXES = True

ID_SCHEME = os.environ.get("ID_SCHEME", "hash64").lower()

# Clinical note section headers for MIMIC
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

# Sections to skip (admin/metadata, not clinical content)
NOISY_SECTIONS = {
    "Name:", "Unit No:", "Admission Date:", "Discharge Date:", "Date of Birth:",
    "Sex:", "Service:", "Attending:", "Medications on Admission:",
    "Discharge Medications:", "Followup Instructions:",
}

assert ID_SCHEME in ("hash64", "uuid")

STATE_DIR = Path(f"research/data/snomedgraph/qdrant_state__{COLLECTION}")
STATE_DIR.mkdir(parents=True, exist_ok=True)
PROGRESS_PATH = STATE_DIR / "progress.json"
META_PATH = STATE_DIR / "meta.json"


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
    pooling_strategy: str  # "mean" for this script
    run_signature: Dict[str, str]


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
    """Augment term based on section context."""
    if section == "Allergies:":
        return ("Allergy to " + term + " finding").lower().capitalize()
    elif section == "Chief Complaint:":
        return ("Disorder of " + term).lower().capitalize()
    elif section == "Major Surgical or Invasive Procedure:":
        return (term + " procedure").lower().capitalize()
    elif len(term) <= 4 and term.isupper():
        return term
    else:
        return term.lower().capitalize()


def load_terms_df() -> Tuple[pd.DataFrame, Path]:
    if not TERMS_PARQUET.exists():
        raise FileNotFoundError(
            f"Required terms file not found: {TERMS_PARQUET}\n"
            "Run extract_terms.py to generate terms.parquet."
        )
    return pd.read_parquet(TERMS_PARQUET), TERMS_PARQUET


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
    sig = {
        "collection": COLLECTION,
        "model_name": MODEL_NAME,
        "max_len": str(MAX_LEN),
        "id_scheme": ID_SCHEME,
        "hybrid_mode": "dense_only",
        "pooling_strategy": "mean",
        "terms_fingerprint": file_fingerprint(terms_path),
        "train_ann_fingerprint": file_fingerprint(TRAIN_ANN_PATH) if TRAIN_ANN_PATH.exists() else "missing",
        "train_notes_fingerprint": file_fingerprint(TRAIN_NOTES_PATH) if TRAIN_NOTES_PATH.exists() else "missing",
        "athena_concept_fingerprint": file_fingerprint(ATHENA_CONCEPT_PATH) if ATHENA_CONCEPT_PATH.exists() else "missing",
        "athena_rel_fingerprint": file_fingerprint(ATHENA_RELATIONSHIP_PATH) if ATHENA_RELATIONSHIP_PATH.exists() else "missing",
        "mentions_extractor_version": "v2_meanpool_dense",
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
def encode_batch_mean_pooling(tokenizer, model, texts, device, max_len) -> np.ndarray:
    """Encode texts using mean pooling over all tokens."""
    batch = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    ).to(device)

    out = model(**batch)

    # Mean pooling: average token embeddings weighted by attention mask
    token_embeddings = out.last_hidden_state  # [batch, seq_len, hidden]
    attention_mask = batch["attention_mask"].unsqueeze(-1)  # [batch, seq_len, 1]

    sum_embeddings = (token_embeddings * attention_mask).sum(dim=1)  # [batch, hidden]
    sum_mask = attention_mask.sum(dim=1).clamp(min=1e-9)  # [batch, 1]
    mean_embeddings = sum_embeddings / sum_mask  # [batch, hidden]

    # L2 normalize
    emb = F.normalize(mean_embeddings, p=2, dim=1)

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
        # Dense-only collection (no sparse vectors)
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )
        print(f"Created dense-only collection: {COLLECTION} (MEAN POOLED)")
        return

    cfgs = _extract_vector_configs(existing.config.params.vectors)
    if not cfgs:
        print("WARNING: Could not parse existing vectors config; skipping strict validation.")
        return

    for name, cfg in cfgs.items():
        if hasattr(cfg, "size") and cfg.size != vector_size:
            raise RuntimeError(f"Collection {COLLECTION} vector '{name}' size {cfg.size}, expected {vector_size}")


def ensure_payload_indexes(client: QdrantClient) -> None:
    from qdrant_client.models import PayloadSchemaType
    for field in ("concept_id", "desc_type_id", "semantic_tag", "source", "section"):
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
    key = f"{source}|{concept_id}|{term}|{desc_type_id or ''}"
    return stable_uuid_id(key) if ID_SCHEME == "uuid" else stable_hash64_id(key)


def _clean_mention(text: str) -> Optional[str]:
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


def load_athena_synonyms_df(snomed_concept_ids: set) -> pd.DataFrame:
    """Load synonyms from Athena/OMOP that map to our SNOMED concepts."""
    if not ATHENA_CONCEPT_PATH.exists() or not ATHENA_RELATIONSHIP_PATH.exists():
        print(f"Athena files not found at {ATHENA_DIR}, skipping OMOP synonyms")
        return pd.DataFrame(columns=["concept_id", "term", "source", "desc_type_id"])

    print(f"Loading Athena CONCEPT.csv from {ATHENA_CONCEPT_PATH}...")
    concepts = pd.read_csv(
        ATHENA_CONCEPT_PATH,
        usecols=["concept_id", "concept_name", "vocabulary_id", "concept_code"],
        dtype={"concept_id": int, "concept_code": str},
        sep="\t",
    )

    print(f"Loading Athena CONCEPT_RELATIONSHIP.csv from {ATHENA_RELATIONSHIP_PATH}...")
    concept_relationships = pd.read_csv(
        ATHENA_RELATIONSHIP_PATH,
        usecols=["concept_id_1", "concept_id_2", "relationship_id"],
        dtype={"concept_id_1": int, "concept_id_2": int},
        sep="\t",
    )

    code_list = [str(c) for c in snomed_concept_ids]
    print(f"Subsetting Athena synonyms to {len(code_list):,} SNOMED CT codes")

    athena_synonyms = (
        concepts.loc[
            (concepts.vocabulary_id == "SNOMED") & (concepts.concept_code.isin(code_list)),
            ["concept_id", "concept_code"],
        ]
        .merge(
            concept_relationships.loc[concept_relationships.relationship_id == "Maps to"],
            left_on="concept_id",
            right_on="concept_id_2",
        )
        .drop(columns=["concept_id", "concept_id_2", "relationship_id"])
        .merge(
            concepts.loc[
                ~concepts.vocabulary_id.isin(INVALID_VOCABS),
                ["concept_id", "concept_name", "vocabulary_id"],
            ],
            left_on="concept_id_1",
            right_on="concept_id",
            suffixes=("", "_other"),
            validate="many_to_one",
        )
        .drop(columns=["concept_id", "concept_id_1", "vocabulary_id"])
        .drop_duplicates(keep="first")
        .rename(columns={"concept_code": "concept_id", "concept_name": "term"})
    )

    athena_synonyms["concept_id"] = athena_synonyms.concept_id.astype(str)
    athena_synonyms["source"] = "athena_omop"
    athena_synonyms["desc_type_id"] = "athena_syn"

    print(f"Loaded {len(athena_synonyms):,} synonyms from Athena/OMOP")
    return athena_synonyms[["concept_id", "term", "source", "desc_type_id"]]


def load_mentions_df() -> pd.DataFrame:
    """Load training annotations, extract sections, filter noisy ones, and augment terms."""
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

    print("Extracting sections from notes...")
    note_sections = {}
    for _, row in notes.iterrows():
        note_id = row["note_id"]
        text = row["text"]
        if text:
            note_sections[note_id] = extract_sections(text)
        else:
            note_sections[note_id] = {}

    merged = ann.merge(notes, on="note_id", how="left", validate="many_to_one")
    merged = merged[merged["text"].notna()].copy()

    def _slice(row):
        try:
            s = int(row["start"]); e = int(row["end"])
            txt = row["text"]
            if s < 0 or e <= s or e > len(txt):
                return None
            return txt[s:e]
        except Exception:
            return None

    merged["term_raw"] = merged.apply(_slice, axis=1).apply(_clean_mention)
    merged = merged[merged["term_raw"].notna()].copy()

    def _get_section(row):
        note_id = row["note_id"]
        sections = note_sections.get(note_id, {})
        try:
            s = int(row["start"])
            e = int(row["end"])
            return get_section_for_span(sections, s, e)
        except Exception:
            return None

    merged["section"] = merged.apply(_get_section, axis=1)

    total_before = len(merged)
    noisy_count = merged["section"].isin(NOISY_SECTIONS).sum()
    merged = merged[~merged["section"].isin(NOISY_SECTIONS)].copy()
    print(f"Filtered out {noisy_count:,} mentions from noisy sections ({total_before:,} -> {len(merged):,})")

    merged["term"] = merged.apply(
        lambda row: augment_term_by_section(row["term_raw"], row["section"]),
        axis=1
    )

    section_counts = merged["section"].value_counts(dropna=False)
    print(f"Section distribution (top 10):\n{section_counts.head(10)}")

    out = merged[["concept_id", "term", "section"]].copy()
    out["source"] = "train_data"
    out["desc_type_id"] = "surface_form_aug"
    out = out.drop_duplicates(subset=["concept_id", "term"])

    return out


def upsert_batch(
    client: QdrantClient,
    dense_vectors: np.ndarray,
    batch_df: pd.DataFrame,
) -> int:
    points = []

    for vec, (_, row) in zip(dense_vectors, batch_df.iterrows()):
        concept_id = norm_optional(row["concept_id"])
        term = norm_optional(row["term"])
        if concept_id is None or term is None:
            continue

        desc_type_id = norm_optional(row.get("desc_type_id"))
        source = norm_optional(row.get("source")) or "snomed"

        pid = make_point_id(concept_id, term, desc_type_id, source)

        semantic_tag = norm_optional(row.get("semantic_tag"))
        section = norm_optional(row.get("section"))

        payload = {"concept_id": concept_id, "term": term, "source": source}
        if semantic_tag is not None:
            payload["semantic_tag"] = semantic_tag
        if desc_type_id is not None:
            payload["desc_type_id"] = desc_type_id
        if section is not None:
            payload["section"] = section

        # Dense-only: no sparse vector
        points.append(
            PointStruct(
                id=pid,
                vector=vec.tolist(),
                payload=payload
            )
        )

    if points:
        client.upsert(collection_name=COLLECTION, points=points)
    return len(points)


def main():
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    print("=" * 60)
    print("MEAN POOLING INDEXER (Dense-only, no BM25)")
    print("=" * 60)

    # Load SNOMED terms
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
    df["section"] = None

    concept_tags = (
        df[["concept_id", "semantic_tag"]]
        .dropna(subset=["semantic_tag"])
        .drop_duplicates(subset=["concept_id"])
    )

    # Load mentions
    mentions = load_mentions_df()
    mentions = mentions.merge(
        concept_tags,
        on="concept_id",
        how="left",
        validate="many_to_one",
    )

    # Athena/OMOP synonyms
    snomed_concept_ids = set(df["concept_id"].unique())
    athena_syns = load_athena_synonyms_df(snomed_concept_ids)
    athena_syns = athena_syns.merge(
        concept_tags,
        on="concept_id",
        how="left",
        validate="many_to_one",
    )
    athena_syns["section"] = None

    # Union all sources
    all_df = pd.concat(
        [
            df[["concept_id", "term", "desc_type_id", "semantic_tag", "source", "section"]],
            mentions[["concept_id", "term", "desc_type_id", "semantic_tag", "source", "section"]],
            athena_syns[["concept_id", "term", "desc_type_id", "semantic_tag", "source", "section"]],
        ],
        ignore_index=True,
    )

    sort_cols = ["source", "concept_id", "term", "desc_type_id"]
    all_df = all_df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    total = len(all_df)
    print(f"Loaded SNOMED+mentions+athena rows: {total:,} (snomed={len(df):,}, mentions={len(mentions):,}, athena={len(athena_syns):,})")

    # Save augmented terms
    AUGMENTED_TERMS_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    all_df.to_parquet(AUGMENTED_TERMS_PARQUET, index=False)
    print(f"Saved augmented terms to: {AUGMENTED_TERMS_PARQUET}")

    run_sig = make_run_signature(terms_path)
    prog = read_progress(terms_path, total, run_sig)
    print(f"Resume offset: {prog.next_offset:,}")
    print(f"State dir: {STATE_DIR}")

    client = connect_qdrant()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    mdl = AutoModel.from_pretrained(MODEL_NAME).to(device).eval()

    # Probe vector size
    probe_vec = encode_batch_mean_pooling(tok, mdl, [all_df["term"].iloc[0]], device, MAX_LEN)
    vector_size = int(probe_vec.shape[1])
    print(f"Vector size: {vector_size} (using MEAN POOLING)")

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
        pooling_strategy="mean",
        run_signature=run_sig,
    )
    META_PATH.write_text(json.dumps(asdict(meta), indent=2), encoding="utf-8")

    start_time = time.time()
    offset = prog.next_offset
    batch_idx = offset // BATCH_SIZE

    while offset < total:
        end = min(offset + BATCH_SIZE, total)
        batch_df = all_df.iloc[offset:end]

        vecs = encode_batch_mean_pooling(tok, mdl, batch_df["term"].tolist(), device, MAX_LEN)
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

    print(f"\nDone. Indexed {total:,} points into MEAN POOLED dense-only collection '{COLLECTION}'.")
    print(f"State saved at: {STATE_DIR}")


if __name__ == "__main__":
    main()


# Usage:
# export QDRANT_COLLECTION=snomed_terms_sapbert_meanpool
# python index_qdrant_meanpool.py
