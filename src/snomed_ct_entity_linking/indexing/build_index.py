"""
Build Qdrant hybrid index for SNOMED-CT concept linking.

Creates a collection with:
- Dense vectors: SapBERT embeddings (768 dim, CLS pooling)
- Sparse vectors: BM25 with character 3-grams

Indexes terms from:
- SNOMED-CT RF2 release (via terms.parquet)
- Training annotation surface forms (optional)
- Athena/OMOP synonyms (optional)
"""

import argparse
import hashlib
import json
import re
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    PointStruct,
    SparseIndexParams,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)
from transformers import AutoModel, AutoTokenizer

from snomed_ct_entity_linking.concept_linking.sparse_encoder import BM25SparseEncoder

# Dense vector name in hybrid collection
DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"

# Default batch size for embedding
DEFAULT_BATCH_SIZE = 256
DEFAULT_MAX_LEN = 128

# Section headers for MIMIC notes
SECTION_HEADINGS = [
    "Name:",
    "Unit No:",
    "Admission Date:",
    "Discharge Date:",
    "Allergies:",
    "Attending:",
    "Chief Complaint:",
    "History of Present Illness:",
    "Past Medical History:",
    "Social History:",
    "Family History:",
    "Physical Exam:",
    "Brief Hospital Course:",
    "Medications on Admission:",
    "Discharge Medications:",
    "Discharge Diagnosis:",
    "Discharge Condition:",
    "Discharge Instructions:",
    "Followup Instructions:",
    "Pertinent Results:",
    "Major Surgical or Invasive Procedure:",
]

# Sections to skip (admin/metadata)
NOISY_SECTIONS = {
    "Name:",
    "Unit No:",
    "Admission Date:",
    "Discharge Date:",
    "Attending:",
    "Medications on Admission:",
    "Discharge Medications:",
    "Followup Instructions:",
}


def stable_hash64_id(key: str) -> int:
    """Generate stable 64-bit hash ID from string key."""
    h = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, byteorder="big", signed=False)


def stable_uuid_id(key: str) -> str:
    """Generate stable UUID from string key."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


def make_point_id(
    concept_id: str,
    term: str,
    source: str,
    id_scheme: str = "uuid",
) -> str | int:
    """Generate point ID for Qdrant."""
    key = f"{source}|{concept_id}|{term}"
    return stable_uuid_id(key) if id_scheme == "uuid" else stable_hash64_id(key)


def extract_sections(text: str) -> dict[str, tuple[int, int]]:
    """Extract section boundaries from note text."""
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


def get_section_for_span(
    sections: dict[str, tuple[int, int]],
    start: int,
    end: int,
) -> str | None:
    """Get section name containing the span."""
    for section_name, (sec_start, sec_end) in sections.items():
        if start >= sec_start and end <= sec_end:
            return section_name
    return None


def augment_term_by_section(term: str, section: str | None) -> str:
    """Apply section-aware term augmentation."""
    if section == "Allergies:":
        return f"Allergy to {term} finding".lower().capitalize()
    elif section == "Chief Complaint:":
        return f"Disorder of {term}".lower().capitalize()
    elif section == "Major Surgical or Invasive Procedure:":
        return f"{term} procedure".lower().capitalize()
    elif len(term) <= 4 and term.isupper():
        return term  # Keep acronyms as-is
    else:
        return term.lower().capitalize()


def clean_mention(text: str) -> str | None:
    """Clean and validate mention text."""
    if text is None:
        return None
    s = re.sub(r"\s+", " ", str(text)).strip()
    if not s or len(s) < 2 or len(s) > 200:
        return None
    return s


def load_training_mentions(
    annotations_path: Path,
    notes_path: Path,
) -> pd.DataFrame:
    """
    Load training annotations and extract surface forms with section info.

    Args:
        annotations_path: Path to annotations CSV
        notes_path: Path to notes CSV

    Returns:
        DataFrame with columns: concept_id, term, source, section
    """
    print(f"Loading training annotations from {annotations_path}")
    ann = pd.read_csv(annotations_path, dtype={"note_id": str, "concept_id": str})
    notes = pd.read_csv(notes_path, dtype={"note_id": str, "text": str})

    # Validate columns
    required_ann = {"note_id", "start", "end", "concept_id"}
    required_notes = {"note_id", "text"}
    if not required_ann.issubset(set(ann.columns)):
        raise ValueError(f"Annotations missing columns. Need {required_ann}")
    if not required_notes.issubset(set(notes.columns)):
        raise ValueError(f"Notes missing columns. Need {required_notes}")

    # Extract sections from notes
    print("Extracting sections from notes...")
    note_sections = {}
    for _, row in notes.iterrows():
        note_id = row["note_id"]
        text = row["text"]
        if text:
            note_sections[note_id] = extract_sections(text)
        else:
            note_sections[note_id] = {}

    # Merge annotations with notes
    merged = ann.merge(notes, on="note_id", how="left", validate="many_to_one")
    merged = merged[merged["text"].notna()].copy()

    # Extract mention text
    def slice_mention(row):
        try:
            s, e = int(row["start"]), int(row["end"])
            txt = row["text"]
            if s < 0 or e <= s or e > len(txt):
                return None
            return txt[s:e]
        except Exception:
            return None

    merged["term_raw"] = merged.apply(slice_mention, axis=1).apply(clean_mention)
    merged = merged[merged["term_raw"].notna()].copy()

    # Get section for each mention
    def get_section(row):
        note_id = row["note_id"]
        sections = note_sections.get(note_id, {})
        try:
            s, e = int(row["start"]), int(row["end"])
            return get_section_for_span(sections, s, e)
        except Exception:
            return None

    merged["section"] = merged.apply(get_section, axis=1)

    # Filter noisy sections
    before = len(merged)
    merged = merged[~merged["section"].isin(NOISY_SECTIONS)].copy()
    print(f"Filtered noisy sections: {before:,} -> {len(merged):,}")

    # Apply section-aware augmentation
    merged["term"] = merged.apply(
        lambda row: augment_term_by_section(row["term_raw"], row["section"]),
        axis=1,
    )

    # Build output DataFrame
    out = merged[["concept_id", "term", "section"]].copy()
    out["source"] = "train_data"
    out = out.drop_duplicates(subset=["concept_id", "term"])

    print(f"Loaded {len(out):,} training surface forms")
    return out


@torch.inference_mode()
def encode_batch(
    tokenizer,
    model,
    texts: list[str],
    device: str,
    max_len: int,
) -> np.ndarray:
    """Encode texts to dense embeddings using SapBERT."""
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


def ensure_collection(
    client: QdrantClient,
    collection_name: str,
    vector_size: int,
) -> None:
    """Create or verify Qdrant collection."""
    try:
        client.get_collection(collection_name)
        print(f"Collection '{collection_name}' exists")
        return
    except Exception:
        pass

    # Create hybrid collection
    client.create_collection(
        collection_name=collection_name,
        vectors_config={
            DENSE_VECTOR_NAME: VectorParams(size=vector_size, distance=Distance.COSINE),
        },
        sparse_vectors_config={
            SPARSE_VECTOR_NAME: SparseVectorParams(
                index=SparseIndexParams(on_disk=False),
            ),
        },
    )
    print(f"Created hybrid collection: {collection_name}")


def upsert_batch(
    client: QdrantClient,
    collection_name: str,
    dense_vectors: np.ndarray,
    batch_df: pd.DataFrame,
    sparse_encoder: BM25SparseEncoder,
    id_scheme: str = "uuid",
) -> int:
    """Upsert batch of points to Qdrant."""
    points = []

    for vec, (_, row) in zip(dense_vectors, batch_df.iterrows(), strict=True):
        concept_id = row.get("concept_id")
        term = row.get("term")
        if not concept_id or not term:
            continue

        source = row.get("source", "snomed")
        pid = make_point_id(str(concept_id), str(term), source, id_scheme)

        # Build payload
        payload = {
            "concept_id": str(concept_id),
            "term": str(term),
            "source": source,
        }
        if pd.notna(row.get("semantic_tag")):
            payload["semantic_tag"] = str(row["semantic_tag"])
        if pd.notna(row.get("section")):
            payload["section"] = str(row["section"])

        # Encode sparse vector
        sparse_indices, sparse_values = sparse_encoder.encode(str(term))

        points.append(
            PointStruct(
                id=pid,
                vector={
                    DENSE_VECTOR_NAME: vec.tolist(),
                    SPARSE_VECTOR_NAME: SparseVector(
                        indices=sparse_indices,
                        values=sparse_values,
                    ),
                },
                payload=payload,
            )
        )

    if points:
        client.upsert(collection_name=collection_name, points=points)

    return len(points)


def build_index(
    terms_path: str | Path,
    output_dir: str | Path,
    qdrant_url: str = "http://localhost:6333",
    qdrant_api_key: str | None = None,
    collection_name: str = "snomed_terms_sapbert_hybrid",
    sapbert_model: str = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext",
    annotations_path: str | Path | None = None,
    notes_path: str | Path | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_len: int = DEFAULT_MAX_LEN,
    device: str | None = None,
) -> None:
    """
    Build Qdrant hybrid index from SNOMED terms and training data.

    Args:
        terms_path: Path to terms.parquet (from extract_terms)
        output_dir: Directory for output files (bm25_encoder.pkl, metadata)
        qdrant_url: Qdrant server URL
        qdrant_api_key: Optional Qdrant API key
        collection_name: Name of Qdrant collection
        sapbert_model: HuggingFace model ID for SapBERT
        annotations_path: Optional path to training annotations CSV
        notes_path: Optional path to training notes CSV
        batch_size: Batch size for embedding
        max_len: Maximum token length
        device: Device for inference (cuda, mps, cpu, or None for auto)
    """
    terms_path = Path(terms_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Building index from: {terms_path}")
    print(f"Output directory: {output_dir}")
    print(f"Collection: {collection_name}")

    # Auto-select device
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    print(f"Device: {device}")

    # Load SNOMED terms
    if not terms_path.exists():
        raise FileNotFoundError(f"Terms file not found: {terms_path}")

    df = pd.read_parquet(terms_path)
    df["source"] = "snomed"
    df["section"] = None
    print(f"Loaded {len(df):,} SNOMED terms")

    # Load training mentions if provided
    if annotations_path and notes_path:
        mentions = load_training_mentions(
            Path(annotations_path),
            Path(notes_path),
        )
        # Get semantic tags from SNOMED terms
        concept_tags = (
            df[["concept_id", "semantic_tag"]]
            .dropna(subset=["semantic_tag"])
            .drop_duplicates(subset=["concept_id"])
        )
        mentions = mentions.merge(concept_tags, on="concept_id", how="left")

        # Combine
        all_df = pd.concat(
            [
                df[["concept_id", "term", "semantic_tag", "source", "section"]],
                mentions[["concept_id", "term", "semantic_tag", "source", "section"]],
            ],
            ignore_index=True,
        )
    else:
        all_df = df[["concept_id", "term", "semantic_tag", "source", "section"]].copy()

    all_df = all_df.sort_values(["source", "concept_id", "term"]).reset_index(drop=True)
    total = len(all_df)
    print(f"Total terms to index: {total:,}")

    # Build BM25 encoder
    print("\nBuilding BM25 sparse encoder...")
    sparse_encoder = BM25SparseEncoder()
    sparse_encoder.fit(all_df["term"].tolist())
    print(f"BM25 vocab size: {sparse_encoder.vocab_size:,}")

    # Save BM25 encoder
    bm25_path = output_dir / "bm25_encoder.pkl"
    sparse_encoder.save(bm25_path)
    print(f"Saved BM25 encoder to: {bm25_path}")

    # Save metadata
    meta = {
        "collection": collection_name,
        "model": sapbert_model,
        "total_terms": total,
        "bm25_vocab_size": sparse_encoder.vocab_size,
        "sources": all_df["source"].value_counts().to_dict(),
    }
    meta_path = output_dir / "index_metadata.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    # Connect to Qdrant
    print(f"\nConnecting to Qdrant at {qdrant_url}")
    client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key, timeout=180)

    # Load embedding model
    print(f"Loading SapBERT model: {sapbert_model}")
    tokenizer = AutoTokenizer.from_pretrained(sapbert_model)
    model = AutoModel.from_pretrained(sapbert_model).to(device).eval()

    # Probe vector size
    probe_vec = encode_batch(tokenizer, model, [all_df["term"].iloc[0]], device, max_len)
    vector_size = int(probe_vec.shape[1])
    print(f"Vector size: {vector_size}")

    # Ensure collection exists
    ensure_collection(client, collection_name, vector_size)

    # Index in batches
    print(f"\nIndexing {total:,} terms in batches of {batch_size}...")
    start_time = time.time()
    offset = 0
    log_every = 100

    while offset < total:
        end = min(offset + batch_size, total)
        batch_df = all_df.iloc[offset:end]

        # Encode dense vectors
        vecs = encode_batch(tokenizer, model, batch_df["term"].tolist(), device, max_len)

        # Upsert to Qdrant
        upsert_batch(client, collection_name, vecs, batch_df, sparse_encoder)

        batch_idx = offset // batch_size
        if (batch_idx % log_every) == 0 or end == total:
            elapsed = time.time() - start_time
            rate = end / elapsed if elapsed > 0 else 0
            print(f"  Indexed {end:,}/{total:,} ({rate:.1f} terms/sec)")

        offset = end

    elapsed = time.time() - start_time
    print(f"\nDone! Indexed {total:,} terms in {elapsed:.1f}s")
    print(f"Collection: {collection_name}")
    print(f"BM25 encoder: {bm25_path}")


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Build Qdrant hybrid index for SNOMED-CT concept linking",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  build-index --terms data/terms.parquet --output-dir data/index --qdrant-url http://localhost:6333

  build-index --terms terms.parquet --output-dir index \\
    --annotations train_ann.csv --notes train_notes.csv \\
    --collection snomed_hybrid_v1
""",
    )
    parser.add_argument(
        "--terms",
        required=True,
        help="Path to terms.parquet (from extract-terms)",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Output directory for BM25 encoder and metadata",
    )
    parser.add_argument(
        "--qdrant-url",
        default="http://localhost:6333",
        help="Qdrant server URL (default: http://localhost:6333)",
    )
    parser.add_argument(
        "--qdrant-api-key",
        help="Qdrant API key (optional)",
    )
    parser.add_argument(
        "--collection",
        default="snomed_terms_sapbert_hybrid",
        help="Qdrant collection name",
    )
    parser.add_argument(
        "--sapbert-model",
        default="cambridgeltl/SapBERT-from-PubMedBERT-fulltext",
        help="SapBERT model name or path",
    )
    parser.add_argument(
        "--annotations",
        help="Path to training annotations CSV (optional)",
    )
    parser.add_argument(
        "--notes",
        help="Path to training notes CSV (optional)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Batch size for embedding (default: {DEFAULT_BATCH_SIZE})",
    )
    parser.add_argument(
        "--device",
        choices=["cuda", "mps", "cpu"],
        help="Device for inference (default: auto-detect)",
    )

    args = parser.parse_args()

    build_index(
        terms_path=args.terms,
        output_dir=args.output_dir,
        qdrant_url=args.qdrant_url,
        qdrant_api_key=args.qdrant_api_key,
        collection_name=args.collection,
        sapbert_model=args.sapbert_model,
        annotations_path=args.annotations,
        notes_path=args.notes,
        batch_size=args.batch_size,
        device=args.device,
    )


if __name__ == "__main__":
    main()
