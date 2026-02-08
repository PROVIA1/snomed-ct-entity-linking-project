"""
Build Qdrant index for SNOMED-CT concept linking using KRISSBERT.

Creates a collection with:
- Dense vectors: KRISSBERT embeddings (768 dim, CLS pooling)
- Entity markers: <ENT> / </ENT> wrapped around terms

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
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)
from transformers import AutoModel, AutoTokenizer

# Entity markers
ENT_START = "<ENT>"
ENT_END = "</ENT>"

# KRISSBERT model
DEFAULT_MODEL = "microsoft/BiomedNLP-KRISSBERT-PubMed-UMLS-EL"

# Default batch size for embedding
DEFAULT_BATCH_SIZE = 256
DEFAULT_MAX_LEN = 128

# Default context window for training mentions
DEFAULT_CONTEXT_WINDOW = 10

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


def wrap_with_markers(term: str) -> str:
    """Wrap a term with KRISSBERT entity markers."""
    return f"{ENT_START} {term} {ENT_END}"


def build_krissbert_text(
    mention: str,
    left_context: str = "",
    right_context: str = "",
) -> str:
    """Build KRISSBERT-style text with entity markers and context."""
    parts = []
    if left_context:
        parts.append(left_context)
    parts.append(f"{ENT_START} {mention} {ENT_END}")
    if right_context:
        parts.append(right_context)
    return " ".join(parts)


def extract_context_window(
    text: str,
    start: int,
    end: int,
    window_words: int = 10,
) -> tuple[str, str, str]:
    """Extract context window around a mention."""
    if not text or start < 0 or end > len(text):
        return "", "", ""

    mention = text[start:end]

    left_text = text[:start]
    left_words = left_text.split()
    left_context = " ".join(left_words[-window_words:]) if left_words else ""

    right_text = text[end:]
    right_words = right_text.split()
    right_context = " ".join(right_words[:window_words]) if right_words else ""

    return left_context, mention, right_context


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
    index_text: str | None = None,
    id_scheme: str = "uuid",
) -> str | int:
    """Generate point ID for Qdrant."""
    if index_text:
        key = f"{source}|{concept_id}|{index_text}"
    else:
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
    context_window: int = DEFAULT_CONTEXT_WINDOW,
) -> pd.DataFrame:
    """
    Load training annotations and extract surface forms with context.

    Args:
        annotations_path: Path to annotations CSV
        notes_path: Path to notes CSV
        context_window: Words of context on each side

    Returns:
        DataFrame with columns: concept_id, term, index_text, source, section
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

    # Pre-compute sections for all notes
    print("Extracting sections from notes...")
    note_sections = {}
    note_texts = {}
    for _, row in notes.iterrows():
        note_id = row["note_id"]
        text = row["text"]
        note_texts[note_id] = text
        if text:
            note_sections[note_id] = extract_sections(text)
        else:
            note_sections[note_id] = {}

    # Merge annotations with notes
    merged = ann.merge(notes, on="note_id", how="left", validate="many_to_one")
    merged = merged[merged["text"].notna()].copy()

    results = []

    for _, row in merged.iterrows():
        try:
            s, e = int(row["start"]), int(row["end"])
            txt = row["text"]
            note_id = row["note_id"]
            concept_id = row["concept_id"]

            if s < 0 or e <= s or e > len(txt):
                continue

            # Get section
            sections = note_sections.get(note_id, {})
            section = get_section_for_span(sections, s, e)

            # Skip noisy sections
            if section in NOISY_SECTIONS:
                continue

            # Extract mention
            mention = txt[s:e]
            mention_clean = clean_mention(mention)
            if not mention_clean:
                continue

            # Extract context and build index text
            left_ctx, _, right_ctx = extract_context_window(txt, s, e, context_window)
            index_text = build_krissbert_text(mention_clean, left_ctx, right_ctx)

            results.append(
                {
                    "concept_id": concept_id,
                    "term": mention_clean,
                    "index_text": index_text,
                    "source": "train_data",
                    "section": section,
                }
            )

        except Exception:
            continue

    out = pd.DataFrame(results)
    if len(out) > 0:
        out = out.drop_duplicates(subset=["concept_id", "index_text"])

    print(f"Loaded {len(out):,} training surface forms (with context)")
    return out


def add_entity_markers_to_tokenizer(tokenizer) -> bool:
    """Add <ENT> and </ENT> special tokens if not present."""
    special_tokens = [ENT_START, ENT_END]
    existing = set(tokenizer.get_vocab().keys())
    to_add = [t for t in special_tokens if t not in existing]

    if to_add:
        tokenizer.add_special_tokens({"additional_special_tokens": to_add})
        print(f"Added special tokens: {to_add}")
        return True
    return False


@torch.inference_mode()
def encode_batch(
    tokenizer,
    model,
    texts: list[str],
    device: str,
    max_len: int,
) -> np.ndarray:
    """Encode texts to dense embeddings using KRISSBERT with CLS pooling."""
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

    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
    )
    print(f"Created collection: {collection_name}")

    # Create payload indexes for filtering
    for field in ("concept_id", "semantic_tag", "source", "section"):
        try:
            client.create_payload_index(
                collection_name=collection_name,
                field_name=field,
                field_schema=PayloadSchemaType.KEYWORD,
            )
        except Exception:
            pass


def upsert_batch(
    client: QdrantClient,
    collection_name: str,
    dense_vectors: np.ndarray,
    batch_df: pd.DataFrame,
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
        index_text = row.get("index_text")
        pid = make_point_id(str(concept_id), str(term), source, index_text, id_scheme)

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

        points.append(
            PointStruct(
                id=pid,
                vector=vec.tolist(),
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
    collection_name: str = "snomed_krissbert",
    model_name: str = DEFAULT_MODEL,
    annotations_path: str | Path | None = None,
    notes_path: str | Path | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_len: int = DEFAULT_MAX_LEN,
    context_window: int = DEFAULT_CONTEXT_WINDOW,
    device: str | None = None,
) -> None:
    """
    Build Qdrant dense index from SNOMED terms using KRISSBERT.

    Args:
        terms_path: Path to terms.parquet (from extract_terms)
        output_dir: Directory for output files (metadata)
        qdrant_url: Qdrant server URL
        qdrant_api_key: Optional Qdrant API key
        collection_name: Name of Qdrant collection
        model_name: HuggingFace model ID for KRISSBERT
        annotations_path: Optional path to training annotations CSV
        notes_path: Optional path to training notes CSV
        batch_size: Batch size for embedding
        max_len: Maximum token length
        context_window: Context window size for training mentions
        device: Device for inference (cuda, mps, cpu, or None for auto)
    """
    terms_path = Path(terms_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Building KRISSBERT index from: {terms_path}")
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
    # Wrap terms with entity markers
    df["index_text"] = df["term"].apply(wrap_with_markers)
    print(f"Loaded {len(df):,} SNOMED terms")

    # Load training mentions if provided
    if annotations_path and notes_path:
        mentions = load_training_mentions(
            Path(annotations_path),
            Path(notes_path),
            context_window=context_window,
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
                df[["concept_id", "term", "index_text", "semantic_tag", "source", "section"]],
                mentions[["concept_id", "term", "index_text", "semantic_tag", "source", "section"]],
            ],
            ignore_index=True,
        )
    else:
        all_df = df[["concept_id", "term", "index_text", "semantic_tag", "source", "section"]].copy()

    all_df = all_df.sort_values(["source", "concept_id", "term"]).reset_index(drop=True)
    total = len(all_df)
    print(f"Total terms to index: {total:,}")

    # Save metadata
    meta = {
        "collection": collection_name,
        "model": model_name,
        "total_terms": total,
        "index_type": "dense_only",
        "entity_markers": [ENT_START, ENT_END],
        "sources": all_df["source"].value_counts().to_dict(),
    }
    meta_path = output_dir / "index_metadata.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    # Connect to Qdrant
    print(f"\nConnecting to Qdrant at {qdrant_url}")
    client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key, timeout=180)

    # Load embedding model
    print(f"Loading KRISSBERT model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()

    # Add entity markers to tokenizer
    if add_entity_markers_to_tokenizer(tokenizer):
        model.resize_token_embeddings(len(tokenizer))
        print(f"Resized embeddings to {len(tokenizer)}")

    # Probe vector size
    probe_vec = encode_batch(tokenizer, model, [all_df["index_text"].iloc[0]], device, max_len)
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

        # Encode using index_text (already has entity markers)
        vecs = encode_batch(tokenizer, model, batch_df["index_text"].tolist(), device, max_len)

        # Upsert to Qdrant
        upsert_batch(client, collection_name, vecs, batch_df)

        batch_idx = offset // batch_size
        if (batch_idx % log_every) == 0 or end == total:
            elapsed = time.time() - start_time
            rate = end / elapsed if elapsed > 0 else 0
            print(f"  Indexed {end:,}/{total:,} ({rate:.1f} terms/sec)")

        offset = end

    elapsed = time.time() - start_time
    print(f"\nDone! Indexed {total:,} terms in {elapsed:.1f}s")
    print(f"Collection: {collection_name}")
    print(f"Metadata: {meta_path}")


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Build Qdrant KRISSBERT index for SNOMED-CT concept linking",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  build-index --terms data/terms.parquet --output-dir data/index --qdrant-url http://localhost:6333

  build-index --terms terms.parquet --output-dir index \\
    --annotations train_ann.csv --notes train_notes.csv \\
    --collection snomed_krissbert_v1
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
        help="Output directory for metadata",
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
        default="snomed_krissbert",
        help="Qdrant collection name (default: snomed_krissbert)",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"KRISSBERT model name or path (default: {DEFAULT_MODEL})",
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
        "--context-window",
        type=int,
        default=DEFAULT_CONTEXT_WINDOW,
        help=f"Context window for training mentions (default: {DEFAULT_CONTEXT_WINDOW})",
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
        model_name=args.model,
        annotations_path=args.annotations,
        notes_path=args.notes,
        batch_size=args.batch_size,
        context_window=args.context_window,
        device=args.device,
    )


if __name__ == "__main__":
    main()
