"""Vector store operations for SNOMED entity linking.

This module provides functions for interacting with Qdrant vector database
for storing and searching SNOMED term embeddings.

Key components:
- Connection management: connect_qdrant()
- Collection management: ensure_collection()
- Indexing: upsert_vectors(), make_point_id()
- Searching: search_vectors(), search_batch(), search_filtered()
- Deduplication: dedupe_by_concept()
"""

from __future__ import annotations

import hashlib
import os
from typing import List, Dict, Any, Optional

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    PointStruct,
    VectorParams,
    PayloadSchemaType,
    Filter,
    FieldCondition,
    MatchAny,
    QueryRequest,
)

from .config import load_config
from .utils import norm_optional


# Default fetch limit for search (fetch more, dedupe to topk)
DEFAULT_FETCH_LIMIT = 5000


def connect_qdrant(
    url: str | None = None,
    api_key: str | None = None,
    timeout: int = 300,
) -> QdrantClient:
    """
    Connect to Qdrant server.

    Args:
        url: Qdrant server URL. Falls back to config or env var QDRANT_URL.
        api_key: API key for authentication. Falls back to env var QDRANT_API_KEY.
        timeout: Connection timeout in seconds.

    Returns:
        Connected QdrantClient instance

    Example:
        >>> client = connect_qdrant()
        >>> client.get_collections()
    """
    if url is None:
        config = load_config()
        url = config.infrastructure.qdrant_url

    if api_key is None:
        api_key = os.environ.get("QDRANT_API_KEY")

    if api_key:
        return QdrantClient(url=url, api_key=api_key, timeout=timeout)
    return QdrantClient(url=url, timeout=timeout)


def ensure_collection(
    client: QdrantClient,
    collection_name: str,
    vector_size: int,
    recreate: bool = False,
) -> bool:
    """
    Create collection if not exists, optionally recreate.

    Creates a Qdrant collection with cosine distance and payload indexes
    for concept_id, semantic_tag, source, and section fields.

    Args:
        client: Connected QdrantClient
        collection_name: Name for the collection
        vector_size: Dimension of vectors (e.g., 768 for BERT)
        recreate: If True, delete existing collection first

    Returns:
        True if collection was created, False if it already existed

    Example:
        >>> client = connect_qdrant()
        >>> ensure_collection(client, "snomed_krissbert", 768)
        True
    """
    if recreate:
        try:
            client.delete_collection(collection_name)
        except Exception:
            pass

    # Check if collection exists
    try:
        existing = client.get_collection(collection_name)
        if existing.points_count >= 0:
            return False
    except Exception:
        pass

    # Create collection
    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
    )

    # Create payload indexes
    for field in ("concept_id", "semantic_tag", "source", "section"):
        try:
            client.create_payload_index(
                collection_name=collection_name,
                field_name=field,
                field_schema=PayloadSchemaType.KEYWORD,
            )
        except Exception:
            pass

    return True


def stable_hash64_id(key: str) -> int:
    """
    Generate a stable 64-bit integer ID from a string key.

    Uses blake2b hash for deterministic ID generation.

    Args:
        key: String key to hash

    Returns:
        64-bit unsigned integer ID
    """
    h = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, byteorder="big", signed=False)


def make_point_id(
    concept_id: str,
    term: str,
    source: str,
    index_key: str | None = None,
) -> int:
    """
    Generate stable point ID for Qdrant.

    Creates a deterministic ID based on source, concept_id, and either
    a custom index_key or the term text. This ensures the same data
    always gets the same ID for upsert operations.

    Args:
        concept_id: SNOMED concept ID
        term: Term text
        source: Source identifier (e.g., "snomed", "train_prototype")
        index_key: Optional custom key (e.g., context hash). If None, uses term.

    Returns:
        64-bit point ID

    Example:
        >>> make_point_id("22298006", "Myocardial infarction", "snomed")
        12345678901234567  # stable hash
    """
    if index_key:
        key = f"{source}|{concept_id}|{index_key}"
    else:
        key = f"{source}|{concept_id}|{term}"
    return stable_hash64_id(key)


def upsert_vectors(
    client: QdrantClient,
    collection_name: str,
    vectors: np.ndarray,
    payloads: List[Dict[str, Any]],
    batch_size: int = 1024,
    show_progress: bool = False,
) -> int:
    """
    Upsert vectors with payloads to Qdrant.

    Each payload should contain at least concept_id, term, and source.
    Point IDs are generated automatically using make_point_id().

    Args:
        client: Connected QdrantClient
        collection_name: Target collection name
        vectors: np.ndarray of shape (n, dim)
        payloads: List of payload dicts (same length as vectors)
        batch_size: Number of points per upsert operation
        show_progress: Whether to show progress bar

    Returns:
        Number of points successfully upserted

    Example:
        >>> payloads = [{"concept_id": "123", "term": "test", "source": "snomed"}]
        >>> upsert_vectors(client, "my_collection", vectors, payloads)
        1
    """
    from tqdm import tqdm

    total_upserted = 0

    iterator = range(0, len(vectors), batch_size)
    if show_progress:
        iterator = tqdm(iterator, desc="Upserting to Qdrant")

    for i in iterator:
        batch_vectors = vectors[i:i + batch_size]
        batch_payloads = payloads[i:i + batch_size]

        points = []
        for vec, payload in zip(batch_vectors, batch_payloads):
            concept_id = norm_optional(payload.get("concept_id"))
            term = norm_optional(payload.get("term"))
            if concept_id is None or term is None:
                continue

            source = norm_optional(payload.get("source")) or "snomed"
            left_ctx = payload.get("left_ctx", "") or ""
            right_ctx = payload.get("right_ctx", "") or ""

            # Create unique key for point ID
            index_key = f"{left_ctx}|{term}|{right_ctx}"
            pid = make_point_id(concept_id, term, source, index_key)

            # Build clean payload
            clean_payload = {
                "concept_id": concept_id,
                "term": term,
                "source": source,
            }

            semantic_tag = norm_optional(payload.get("semantic_tag"))
            if semantic_tag:
                clean_payload["semantic_tag"] = semantic_tag

            section = norm_optional(payload.get("section"))
            if section:
                clean_payload["section"] = section

            # Store truncated context for debugging
            if left_ctx:
                clean_payload["left_ctx"] = left_ctx[:200]
            if right_ctx:
                clean_payload["right_ctx"] = right_ctx[:200]

            points.append(PointStruct(id=pid, vector=vec.tolist(), payload=clean_payload))

        if points:
            client.upsert(collection_name=collection_name, points=points)
            total_upserted += len(points)

    return total_upserted


def dedupe_by_concept(
    hits: List[Any],
    topk: int,
) -> List[Dict[str, Any]]:
    """
    Deduplicate search hits by concept_id, keeping best score per concept.

    When multiple synonyms/terms for the same concept match, keeps only
    the highest-scoring match.

    Args:
        hits: List of Qdrant ScoredPoint objects
        topk: Maximum number of results to return

    Returns:
        List of dicts with concept_id, score, semantic_tag, matched_term, source
    """
    concept_best: Dict[str, Dict[str, Any]] = {}

    for h in hits:
        p = getattr(h, "payload", None) or {}
        if not isinstance(p, dict):
            continue

        concept_id = p.get("concept_id")
        if not concept_id:
            continue

        score = float(getattr(h, "score", 0.0))

        if concept_id not in concept_best or score > concept_best[concept_id]["score"]:
            concept_best[concept_id] = {
                "concept_id": concept_id,
                "score": score,
                "semantic_tag": p.get("semantic_tag"),
                "matched_term": p.get("term"),
                "source": p.get("source"),
            }

    sorted_concepts = sorted(concept_best.values(), key=lambda x: x["score"], reverse=True)
    return sorted_concepts[:topk]


def search_vectors(
    client: QdrantClient,
    collection_name: str,
    query_vector: np.ndarray,
    topk: int = 10,
    fetch_limit: int = DEFAULT_FETCH_LIMIT,
    query_filter: Optional[Filter] = None,
    dedupe: bool = True,
) -> List[Dict[str, Any]]:
    """
    Search for similar vectors in Qdrant.

    Args:
        client: Connected QdrantClient
        collection_name: Collection to search
        query_vector: Query vector (1D numpy array)
        topk: Number of results to return after deduplication
        fetch_limit: Number of raw results to fetch before deduplication
        query_filter: Optional Qdrant filter
        dedupe: Whether to deduplicate by concept_id

    Returns:
        List of result dicts with concept_id, score, matched_term, etc.
    """
    results = client.query_points(
        collection_name=collection_name,
        query=query_vector.tolist(),
        query_filter=query_filter,
        limit=fetch_limit,
        with_payload=True,
    )

    if dedupe:
        return dedupe_by_concept(results.points, topk)
    else:
        # Return raw results without deduplication
        return [
            {
                "concept_id": r.payload.get("concept_id"),
                "score": r.score,
                "semantic_tag": r.payload.get("semantic_tag"),
                "matched_term": r.payload.get("term"),
                "source": r.payload.get("source"),
            }
            for r in results.points[:topk]
        ]


def search_filtered(
    client: QdrantClient,
    collection_name: str,
    query_vector: np.ndarray,
    semantic_types: List[str],
    topk: int = 10,
    fetch_limit: int = DEFAULT_FETCH_LIMIT,
) -> List[Dict[str, Any]]:
    """
    Search with semantic type filtering.

    Restricts search to concepts with matching semantic_tag values.

    Args:
        client: Connected QdrantClient
        collection_name: Collection to search
        query_vector: Query vector
        semantic_types: List of semantic tags to include
        topk: Number of results to return
        fetch_limit: Number of raw results to fetch

    Returns:
        Filtered and deduplicated results
    """
    query_filter = Filter(
        must=[
            FieldCondition(
                key="semantic_tag",
                match=MatchAny(any=semantic_types),
            )
        ]
    )
    return search_vectors(
        client, collection_name, query_vector, topk, fetch_limit, query_filter
    )


def search_batch(
    client: QdrantClient,
    collection_name: str,
    query_vectors: List[np.ndarray],
    topk: int = 10,
    fetch_limit: int = DEFAULT_FETCH_LIMIT,
) -> List[List[Dict[str, Any]]]:
    """
    Batch search Qdrant - much faster than individual queries.

    Args:
        client: Connected QdrantClient
        collection_name: Collection to search
        query_vectors: List of query vectors
        topk: Number of results per query after deduplication
        fetch_limit: Number of raw results per query

    Returns:
        List of result lists, one per query vector
    """
    requests = [
        QueryRequest(
            query=vec.tolist(),
            limit=fetch_limit,
            with_payload=True,
        )
        for vec in query_vectors
    ]

    results = client.query_batch_points(
        collection_name=collection_name,
        requests=requests,
    )

    all_candidates = []
    for res in results:
        hits = res.points if hasattr(res, "points") else res
        candidates = dedupe_by_concept(hits, topk)
        all_candidates.append(candidates)

    return all_candidates


def get_collection_info(
    client: QdrantClient,
    collection_name: str,
) -> Dict[str, Any]:
    """
    Get information about a Qdrant collection.

    Args:
        client: Connected QdrantClient
        collection_name: Collection name

    Returns:
        Dict with points_count, vector_size, etc.

    Raises:
        RuntimeError: If collection doesn't exist
    """
    try:
        info = client.get_collection(collection_name)
        return {
            "points_count": info.points_count,
            "vector_size": info.config.params.vectors.size,
            "status": info.status,
        }
    except Exception as e:
        raise RuntimeError(f"Collection '{collection_name}' not found: {e}")
