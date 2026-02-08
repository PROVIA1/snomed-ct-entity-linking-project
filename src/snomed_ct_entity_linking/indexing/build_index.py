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
import logging
import re
import sys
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

from snomed_ct_entity_linking.concept_linking.utils import (
    ENT_END,
    ENT_START,
    NO_CONTEXT_SECTIONS,
    NOISY_SECTIONS,
    SECTION_HEADINGS,
    add_entity_markers_to_tokenizer,
    build_query,
    extract_context_window,
    extract_sections,
    get_device,
    get_section_for_span,
    wrap_with_markers,
)
from snomed_ct_entity_linking.config import get_config

logger = logging.getLogger(__name__)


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
    key = f"{source}|{concept_id}|{index_text}" if index_text else f"{source}|{concept_id}|{term}"
    return stable_uuid_id(key) if id_scheme == "uuid" else stable_hash64_id(key)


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
    context_window: int | None = None,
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
    if context_window is None:
        context_window = get_config().search.context_window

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

            # Check if this is a NO_CONTEXT section (structured lists where context doesn't help)
            if section in NO_CONTEXT_SECTIONS:
                # Use term only, no surrounding context
                index_text = wrap_with_markers(mention_clean)
            else:
                # Extract context and build index text
                left_ctx, _, right_ctx = extract_context_window(txt, s, e, context_window)
                index_text = build_query(mention_clean, left_ctx, right_ctx)

            results.append(
                {
                    "concept_id": concept_id,
                    "term": mention_clean,
                    "index_text": index_text,
                    "source": "train_data",
                    "section": section,
                }
            )

        except Exception as e:
            logger.debug(f"Skipping annotation: {e}")
            continue

    out = pd.DataFrame(results)
    if len(out) > 0:
        out = out.drop_duplicates(subset=["concept_id", "index_text"])

    print(f"Loaded {len(out):,} training surface forms (with context)")
    return out


# Vocabularies to exclude when loading Athena synonyms
INVALID_VOCABS = (
    "SNOMED", "CAP", "CPT4", "MedDRA", "Gemscript",
    "ICD10CN", "ICD10GM", "ICD9ProcCN", "OPS",
)

# SNOMED relationship types of interest for ontology pseudo-sentences
RELATIONSHIP_TYPES = {
    "116680003": "Is a",
    "363698007": "Finding site",
    "116676008": "Associated morphology",
    "260686004": "Method",
    "363714003": "Interprets",
    "405813007": "Procedure site",
    "370135005": "Pathological process",
    "42752001": "Due to",
    "246075003": "Causative agent",
    "363700003": "Direct morphology",
    "405814001": "Procedure site indirect",
}


def load_athena_synonyms(
    snomed_concept_ids: set[str],
    concept_path: str | Path,
    relationship_path: str | Path,
) -> pd.DataFrame:
    """
    Load OMOP/Athena synonyms that map to SNOMED concepts.

    Args:
        snomed_concept_ids: Set of SNOMED concept IDs to find synonyms for
        concept_path: Path to Athena CONCEPT.csv
        relationship_path: Path to Athena CONCEPT_RELATIONSHIP.csv

    Returns:
        DataFrame with columns: concept_id, term, semantic_tag, source, section
    """
    concept_path = Path(concept_path)
    relationship_path = Path(relationship_path)

    if not concept_path.exists():
        logger.warning(f"Athena CONCEPT.csv not found: {concept_path}")
        return pd.DataFrame(columns=["concept_id", "term", "semantic_tag", "source", "section"])

    if not relationship_path.exists():
        logger.warning(f"Athena CONCEPT_RELATIONSHIP.csv not found: {relationship_path}")
        return pd.DataFrame(columns=["concept_id", "term", "semantic_tag", "source", "section"])

    print(f"Loading Athena CONCEPT.csv...")
    concepts = pd.read_csv(
        concept_path,
        usecols=["concept_id", "concept_name", "vocabulary_id", "concept_code"],
        dtype={"concept_id": int, "concept_code": str},
        sep="\t",
    )

    print(f"Loading Athena CONCEPT_RELATIONSHIP.csv...")
    rels = pd.read_csv(
        relationship_path,
        usecols=["concept_id_1", "concept_id_2", "relationship_id"],
        dtype={"concept_id_1": int, "concept_id_2": int},
        sep="\t",
    )

    code_list = list(snomed_concept_ids)
    print(f"Filtering to {len(code_list):,} SNOMED codes...")

    athena_syns = (
        concepts.loc[
            (concepts.vocabulary_id == "SNOMED") & (concepts.concept_code.isin(code_list)),
            ["concept_id", "concept_code"],
        ]
        .merge(
            rels.loc[rels.relationship_id == "Maps to"],
            left_on="concept_id",
            right_on="concept_id_2",
        )
        .drop(columns=["concept_id", "concept_id_2", "relationship_id"])
        .merge(
            concepts.loc[
                ~concepts.vocabulary_id.isin(INVALID_VOCABS),
                ["concept_id", "concept_name"],
            ],
            left_on="concept_id_1",
            right_on="concept_id",
        )
        .drop(columns=["concept_id", "concept_id_1"])
        .drop_duplicates()
        .rename(columns={"concept_code": "concept_id", "concept_name": "term"})
    )

    athena_syns["concept_id"] = athena_syns.concept_id.astype(str)
    athena_syns["source"] = "athena_omop"
    athena_syns["semantic_tag"] = None
    athena_syns["section"] = None

    print(f"Loaded {len(athena_syns):,} Athena/OMOP synonyms")
    return athena_syns[["concept_id", "term", "semantic_tag", "source", "section"]]


def load_snomed_rf2_data(rf2_root: Path) -> tuple[pd.DataFrame, dict, dict]:
    """
    Load SNOMED RF2 relationships, descriptions, and text definitions.

    Args:
        rf2_root: Path to RF2 release directory

    Returns:
        (relationships_df, term_lookup_dict, text_definitions_dict)
    """
    from glob import glob

    FSN_TYPE = "900000000000003001"
    SYN_TYPE = "900000000000013009"
    INFERRED_TYPE = "900000000000011006"

    # Find RF2 files
    rel_files = glob(str(rf2_root / "Snapshot/Terminology/sct2_Relationship_*.txt"))
    desc_files = glob(str(rf2_root / "Snapshot/Terminology/sct2_Description_*.txt"))
    def_files = glob(str(rf2_root / "Snapshot/Terminology/sct2_TextDefinition_*.txt"))

    if not rel_files:
        logger.warning(f"No relationship file found in {rf2_root}")
        return pd.DataFrame(), {}, {}

    if not desc_files:
        logger.warning(f"No description file found in {rf2_root}")
        return pd.DataFrame(), {}, {}

    print(f"Loading SNOMED RF2 relationships...")
    rels = pd.read_csv(
        rel_files[0],
        sep="\t",
        usecols=["sourceId", "destinationId", "typeId", "active", "characteristicTypeId"],
        dtype=str,
        keep_default_na=False,
    )
    rels = rels[rels["active"] == "1"].copy()
    rels = rels[rels["characteristicTypeId"] == INFERRED_TYPE].copy()
    rels = rels[rels["typeId"].isin(RELATIONSHIP_TYPES.keys())].copy()

    print(f"Loading SNOMED RF2 descriptions...")
    descs = pd.read_csv(
        desc_files[0],
        sep="\t",
        usecols=["conceptId", "term", "typeId", "active"],
        dtype=str,
        keep_default_na=False,
    )
    descs = descs[descs["active"] == "1"].copy()
    descs = descs[descs["term"].str.strip() != ""].copy()
    descs = descs[descs["typeId"].isin([FSN_TYPE, SYN_TYPE])].copy()

    # Build term lookup
    desc_lookup = {}
    for _, row in descs[descs["typeId"] == FSN_TYPE].iterrows():
        cid = row["conceptId"]
        term = str(row["term"])
        # Strip FSN semantic tag
        term = re.sub(r"\s*\([^)]+\)$", "", term).strip()
        if term:
            desc_lookup[cid] = term

    for _, row in descs[descs["typeId"] == SYN_TYPE].iterrows():
        cid = row["conceptId"]
        term = str(row["term"]).strip()
        if len(term) > 100:
            continue
        if term:
            desc_lookup[cid] = term

    # Load TextDefinitions (optional)
    text_defs = {}
    if def_files:
        print(f"Loading SNOMED RF2 TextDefinitions...")
        defs = pd.read_csv(
            def_files[0],
            sep="\t",
            usecols=["conceptId", "term", "active"],
            dtype=str,
            keep_default_na=False,
        )
        defs = defs[defs["active"] == "1"].copy()
        for _, row in defs.iterrows():
            cid = row["conceptId"]
            if cid not in text_defs:
                definition = str(row["term"]).strip()
                if len(definition) > 300:
                    definition = definition[:297] + "..."
                text_defs[cid] = definition
        print(f"Loaded {len(text_defs):,} TextDefinitions")

    print(f"Loaded {len(rels):,} relationships of interest")
    return rels, desc_lookup, text_defs


def generate_ontology_pseudosentences(
    terms_df: pd.DataFrame,
    rels: pd.DataFrame,
    desc_lookup: dict,
    text_defs: dict,
    concept_id_to_tag: dict,
    max_sentences: int = 10,
) -> pd.DataFrame:
    """
    Generate ontology-derived pseudo-sentences from SNOMED relationships.

    Creates contextual sentences based on:
    - Parent (Is-a) relationships
    - Finding site, Associated morphology, etc.
    - Text definitions

    Args:
        terms_df: DataFrame with concept_id, term columns
        rels: Relationships DataFrame from load_snomed_rf2_data()
        desc_lookup: Term lookup dict
        text_defs: Text definitions dict
        concept_id_to_tag: Concept ID to semantic tag mapping
        max_sentences: Max sentences per concept-term pair

    Returns:
        DataFrame with columns: concept_id, term, index_text, semantic_tag, source, section
    """
    if rels is None or len(rels) == 0:
        return pd.DataFrame(columns=["concept_id", "term", "index_text", "semantic_tag", "source", "section"])

    rel_groups = rels.groupby("sourceId")
    pseudo_sentences = []

    # Get unique concept_id + term pairs
    term_pairs = terms_df[["concept_id", "term"]].drop_duplicates()

    print(f"Generating ontology pseudo-sentences for {len(term_pairs):,} terms...")

    for _, row in term_pairs.iterrows():
        concept_id = row["concept_id"]
        term = row["term"]

        semantic_tag = concept_id_to_tag.get(concept_id)
        tag_part = f" ({semantic_tag})" if semantic_tag else ""

        if concept_id not in rel_groups.groups:
            # No relationships, create simple entry with definition if available
            if concept_id in text_defs:
                sentence = f"Definition of {ENT_START} {term} {ENT_END}: {text_defs[concept_id]}"
                pseudo_sentences.append({
                    "concept_id": concept_id, "term": term, "index_text": sentence,
                    "semantic_tag": semantic_tag, "source": "snomed_ontology", "section": None,
                })
            continue

        group = rel_groups.get_group(concept_id)
        rel_info = {}
        parents = []

        for _, rel in group.iterrows():
            type_id = rel["typeId"]
            dest_id = rel["destinationId"]
            type_name = RELATIONSHIP_TYPES.get(type_id)
            dest_term = desc_lookup.get(dest_id)

            if not dest_term or not type_name:
                continue

            if type_id == "116680003":  # Is a
                if dest_term not in parents:
                    parents.append(dest_term)
            else:
                if type_name not in rel_info:
                    rel_info[type_name] = []
                if dest_term not in rel_info[type_name]:
                    rel_info[type_name].append(dest_term)

        concept_sentences = []

        # Text definition
        if concept_id in text_defs:
            sentence = f"Definition of {ENT_START} {term} {ENT_END}: {text_defs[concept_id]}"
            concept_sentences.append(sentence)

        # Parent relationships
        for parent_term in parents[:3]:
            sentence = f"A {ENT_START} {term} {ENT_END}{tag_part} is a type of {parent_term}."
            concept_sentences.append(sentence)

        # Other relationships
        for rel_name, values in rel_info.items():
            for value in values[:2]:
                sentence = f"{ENT_START} {term} {ENT_END}. {rel_name}: {value}."
                concept_sentences.append(sentence)

        # Combined sentence
        if parents and rel_info:
            parent_str = parents[0]
            key_rels = []
            for rel_name in ["Finding site", "Associated morphology", "Causative agent", "Method"]:
                if rel_name in rel_info:
                    key_rels.append(f"{rel_name.lower()}: {rel_info[rel_name][0]}")
            if key_rels:
                rel_str = ", ".join(key_rels[:3])
                sentence = f"{ENT_START} {term} {ENT_END} is a {parent_str} with {rel_str}."
                concept_sentences.append(sentence)

        for sentence in concept_sentences[:max_sentences]:
            pseudo_sentences.append({
                "concept_id": concept_id, "term": term, "index_text": sentence,
                "semantic_tag": semantic_tag, "source": "snomed_ontology", "section": None,
            })

    out = pd.DataFrame(pseudo_sentences)
    if len(out) > 0:
        out = out.drop_duplicates(subset=["concept_id", "index_text"])

    print(f"Generated {len(out):,} ontology pseudo-sentences")
    return out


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
        except Exception as e:
            # Index may already exist
            logger.debug(f"Could not create index for {field}: {e}")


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
    qdrant_url: str | None = None,
    qdrant_api_key: str | None = None,
    collection_name: str | None = None,
    model_name: str | None = None,
    annotations_path: str | Path | None = None,
    notes_path: str | Path | None = None,
    batch_size: int | None = None,
    max_len: int | None = None,
    context_window: int | None = None,
    device: str | None = None,
    use_athena_synonyms: bool | None = None,
    athena_concept_path: str | Path | None = None,
    athena_relationship_path: str | Path | None = None,
    use_ontology_sentences: bool | None = None,
    rf2_root: str | Path | None = None,
    max_ontology_sentences: int | None = None,
) -> None:
    """
    Build Qdrant dense index from SNOMED terms using KRISSBERT.

    All parameters default to values from config.yaml.

    Args:
        terms_path: Path to terms.parquet (from extract_terms)
        output_dir: Directory for output files (metadata)
        qdrant_url: Qdrant server URL
        qdrant_api_key: Qdrant API key
        collection_name: Name of Qdrant collection
        model_name: HuggingFace model ID for KRISSBERT
        annotations_path: Path to training annotations CSV
        notes_path: Path to training notes CSV
        batch_size: Batch size for embedding
        max_len: Maximum token length
        context_window: Context window size for training mentions
        device: Device for inference (cuda, mps, cpu, or None for auto)
        use_athena_synonyms: Include Athena/OMOP synonyms
        athena_concept_path: Path to Athena CONCEPT.csv
        athena_relationship_path: Path to Athena CONCEPT_RELATIONSHIP.csv
        use_ontology_sentences: Generate ontology pseudo-sentences
        rf2_root: Path to SNOMED RF2 release directory (for ontology sentences)
        max_ontology_sentences: Max pseudo-sentences per concept
    """
    config = get_config()

    # Apply config defaults
    qdrant_url = qdrant_url or config.qdrant.url
    qdrant_api_key = qdrant_api_key or config.qdrant.api_key
    collection_name = collection_name or config.qdrant.collection
    model_name = model_name or config.models.krissbert
    batch_size = batch_size or config.processing.batch_size
    max_len = max_len or config.search.max_length
    context_window = context_window or config.search.context_window

    # New config defaults
    if use_athena_synonyms is None:
        use_athena_synonyms = config.indexing.use_athena_synonyms
    if use_ontology_sentences is None:
        use_ontology_sentences = config.indexing.use_ontology_sentences
    if max_ontology_sentences is None:
        max_ontology_sentences = config.indexing.max_ontology_sentences
    athena_concept_path = athena_concept_path or config.data.athena_concept
    athena_relationship_path = athena_relationship_path or config.data.athena_relationship
    rf2_root = rf2_root or config.data.rf2_root

    terms_path = Path(terms_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Building KRISSBERT index from: {terms_path}")
    print(f"Output directory: {output_dir}")
    print(f"Collection: {collection_name}")
    if use_athena_synonyms:
        print(f"Athena synonyms: ENABLED")
    if use_ontology_sentences:
        print(f"Ontology pseudo-sentences: ENABLED (max {max_ontology_sentences}/concept)")

    # Auto-select device
    device_obj = get_device(device)
    device = str(device_obj)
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

    # Get semantic tags lookup
    concept_tags = (
        df[["concept_id", "semantic_tag"]]
        .dropna(subset=["semantic_tag"])
        .drop_duplicates(subset=["concept_id"])
    )
    concept_id_to_tag = dict(zip(concept_tags["concept_id"], concept_tags["semantic_tag"]))

    # Collect all dataframes to combine
    all_dfs = [df[["concept_id", "term", "index_text", "semantic_tag", "source", "section"]]]

    # Load training mentions if provided
    if annotations_path and notes_path:
        mentions = load_training_mentions(
            Path(annotations_path),
            Path(notes_path),
            context_window=context_window,
        )
        mentions = mentions.merge(concept_tags, on="concept_id", how="left")
        all_dfs.append(mentions[["concept_id", "term", "index_text", "semantic_tag", "source", "section"]])

    # Load Athena/OMOP synonyms if enabled
    if use_athena_synonyms and athena_concept_path and athena_relationship_path:
        snomed_ids = set(df["concept_id"].unique())
        athena_df = load_athena_synonyms(snomed_ids, athena_concept_path, athena_relationship_path)
        if len(athena_df) > 0:
            athena_df = athena_df.merge(concept_tags, on="concept_id", how="left")
            athena_df["index_text"] = athena_df["term"].apply(wrap_with_markers)
            all_dfs.append(athena_df[["concept_id", "term", "index_text", "semantic_tag", "source", "section"]])

    # Generate ontology pseudo-sentences if enabled
    if use_ontology_sentences and rf2_root:
        rf2_root_path = Path(rf2_root)
        if rf2_root_path.exists():
            rels, desc_lookup, text_defs = load_snomed_rf2_data(rf2_root_path)
            if len(rels) > 0:
                ontology_df = generate_ontology_pseudosentences(
                    terms_df=df[["concept_id", "term"]],
                    rels=rels,
                    desc_lookup=desc_lookup,
                    text_defs=text_defs,
                    concept_id_to_tag=concept_id_to_tag,
                    max_sentences=max_ontology_sentences,
                )
                if len(ontology_df) > 0:
                    all_dfs.append(ontology_df[["concept_id", "term", "index_text", "semantic_tag", "source", "section"]])
        else:
            logger.warning(f"RF2 root not found for ontology sentences: {rf2_root}")

    # Combine all sources
    all_df = pd.concat(all_dfs, ignore_index=True)
    all_df = all_df.drop_duplicates(subset=["source", "concept_id", "index_text"])
    all_df = all_df.sort_values(["source", "concept_id", "term"]).reset_index(drop=True)
    total = len(all_df)

    # Print source breakdown
    print(f"\nTotal terms to index: {total:,}")
    for source, count in all_df["source"].value_counts().items():
        print(f"  - {source}: {count:,}")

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
    if add_entity_markers_to_tokenizer(tokenizer, model):
        print(f"Added entity markers, resized embeddings to {len(tokenizer)}")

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
    config = get_config()

    parser = argparse.ArgumentParser(
        description="Build Qdrant KRISSBERT index for SNOMED-CT concept linking",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  build-index --terms data/terms.parquet --output-dir data/index

  build-index --terms terms.parquet --output-dir index \\
    --annotations train_ann.csv --notes train_notes.csv \\
    --collection snomed_krissbert_v1

All options default to values from config.yaml.
""",
    )
    parser.add_argument(
        "--terms",
        default=config.data.terms_parquet,
        help=f"Path to terms.parquet (default: {config.data.terms_parquet})",
    )
    parser.add_argument(
        "--output-dir",
        default=config.data.index_output_dir,
        help=f"Output directory for metadata (default: {config.data.index_output_dir})",
    )
    parser.add_argument(
        "--qdrant-url",
        default=config.qdrant.url,
        help=f"Qdrant server URL (default: {config.qdrant.url})",
    )
    parser.add_argument(
        "--qdrant-api-key",
        default=config.qdrant.api_key,
        help="Qdrant API key (optional)",
    )
    parser.add_argument(
        "--collection",
        default=config.qdrant.collection,
        help=f"Qdrant collection name (default: {config.qdrant.collection})",
    )
    parser.add_argument(
        "--model",
        default=config.models.krissbert,
        help=f"KRISSBERT model name or path (default: {config.models.krissbert})",
    )
    parser.add_argument(
        "--annotations",
        default=config.data.train_annotations,
        help=f"Path to training annotations CSV (default: {config.data.train_annotations})",
    )
    parser.add_argument(
        "--notes",
        default=config.data.train_notes,
        help=f"Path to training notes CSV (default: {config.data.train_notes})",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=config.processing.batch_size,
        help=f"Batch size for embedding (default: {config.processing.batch_size})",
    )
    parser.add_argument(
        "--context-window",
        type=int,
        default=config.search.context_window,
        help=f"Context window for training mentions (default: {config.search.context_window})",
    )
    parser.add_argument(
        "--device",
        default=config.processing.device,
        choices=["cuda", "mps", "cpu"],
        help="Device for inference (default: auto-detect)",
    )

    # Advanced indexing options
    parser.add_argument(
        "--use-athena-synonyms",
        action="store_true",
        default=config.indexing.use_athena_synonyms,
        help="Include Athena/OMOP synonyms (~740K terms)",
    )
    parser.add_argument(
        "--athena-concept",
        default=config.data.athena_concept,
        help="Path to Athena CONCEPT.csv",
    )
    parser.add_argument(
        "--athena-relationship",
        default=config.data.athena_relationship,
        help="Path to Athena CONCEPT_RELATIONSHIP.csv",
    )
    parser.add_argument(
        "--use-ontology-sentences",
        action="store_true",
        default=config.indexing.use_ontology_sentences,
        help="Generate relationship-derived pseudo-sentences",
    )
    parser.add_argument(
        "--rf2-root",
        default=config.data.rf2_root,
        help="Path to SNOMED RF2 release directory (for ontology sentences)",
    )
    parser.add_argument(
        "--max-ontology-sentences",
        type=int,
        default=config.indexing.max_ontology_sentences,
        help=f"Max pseudo-sentences per concept (default: {config.indexing.max_ontology_sentences})",
    )

    args = parser.parse_args()

    # Validate required paths
    if not args.terms:
        print("Error: --terms is required (or set data.terms_parquet in config)")
        sys.exit(1)
    if not args.output_dir:
        print("Error: --output-dir is required (or set data.index_output_dir in config)")
        sys.exit(1)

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
        use_athena_synonyms=args.use_athena_synonyms,
        athena_concept_path=args.athena_concept,
        athena_relationship_path=args.athena_relationship,
        use_ontology_sentences=args.use_ontology_sentences,
        rf2_root=args.rf2_root,
        max_ontology_sentences=args.max_ontology_sentences,
    )


if __name__ == "__main__":
    main()
