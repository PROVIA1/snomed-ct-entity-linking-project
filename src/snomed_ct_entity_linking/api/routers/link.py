"""
Concept linking endpoint (linking only, no NER).

Uses KRISSBERT with optional context and semantic type filtering.
"""

import asyncio
import time

from fastapi import APIRouter, HTTPException, Request

from snomed_ct_entity_linking.api.config import settings
from snomed_ct_entity_linking.api.main import get_executor
from snomed_ct_entity_linking.api.models import (
    ConceptCandidate,
    LinkBatchRequest,
    LinkBatchResponse,
    LinkRequest,
    LinkResponse,
    LinkResult,
)

router = APIRouter()


def _link_mentions(
    mentions: list[dict],
    concept_linker,
    top_k: int,
    semantic_types: list[str] | None = None,
) -> list[LinkResult]:
    """
    Link mentions to SNOMED-CT concepts (blocking).

    Args:
        mentions: List of mention dicts with text and optional context
        concept_linker: ConceptLinkerService instance
        top_k: Number of candidates per mention
        semantic_types: Optional list of semantic types to filter by

    Returns:
        List of linking results
    """
    results = []

    for mention_data in mentions:
        text = mention_data["text"]
        left_context = mention_data.get("left_context", "")
        right_context = mention_data.get("right_context", "")

        # Use context-aware linking if context is provided
        if left_context or right_context:
            link_result = concept_linker.link_with_context(
                mention=text,
                left_context=left_context or "",
                right_context=right_context or "",
                top_k=top_k,
                semantic_types=semantic_types,
            )
        else:
            link_result = concept_linker.link(
                mention=text,
                top_k=top_k,
                semantic_types=semantic_types,
            )

        candidates = [
            ConceptCandidate(
                id=c.concept_id,
                term=c.term,
                score=c.score,
                semantic_tag=c.semantic_tag,
            )
            for c in link_result.candidates
        ]
        results.append(LinkResult(mention=link_result.mention, concepts=candidates))

    return results


def _link_mentions_batch(
    mentions: list[str],
    concept_linker,
    top_k: int,
    semantic_types: list[str] | None = None,
) -> list[LinkResult]:
    """
    Link mentions to SNOMED-CT concepts in batch (blocking).

    Args:
        mentions: List of mention texts
        concept_linker: ConceptLinkerService instance
        top_k: Number of candidates per mention
        semantic_types: Optional list of semantic types to filter by

    Returns:
        List of linking results
    """
    linking_results = concept_linker.link_batch(
        mentions, top_k=top_k, semantic_types=semantic_types
    )

    results = []
    for link_result in linking_results:
        candidates = [
            ConceptCandidate(
                id=c.concept_id,
                term=c.term,
                score=c.score,
                semantic_tag=c.semantic_tag,
            )
            for c in link_result.candidates
        ]
        results.append(LinkResult(mention=link_result.mention, concepts=candidates))

    return results


@router.post("/link", response_model=LinkResponse)
async def link_mentions(request: LinkRequest, req: Request) -> LinkResponse:
    """
    Link pre-identified mentions to SNOMED-CT concepts.

    This endpoint runs only the concept linking stage.
    Use this when you already have extracted mentions and want
    to find matching SNOMED-CT concepts.

    Supports:
    - Context-aware linking: Pass left_context and right_context with each mention
    - Semantic type filtering: Pass semantic_types to filter results

    Returns candidate concepts for each input mention, ranked by similarity.
    """
    start_time = time.perf_counter()

    concept_linker = getattr(req.app.state, "concept_linker", None)

    if concept_linker is None:
        raise HTTPException(
            status_code=503,
            detail="Concept linker not loaded. Check server logs.",
        )

    # Convert mentions to dict format
    mention_data = [
        {
            "text": m.text,
            "left_context": m.left_context,
            "right_context": m.right_context,
        }
        for m in request.mentions
    ]
    top_k = request.top_k or settings.top_k_candidates

    # Run blocking inference in thread pool
    loop = asyncio.get_event_loop()
    results = await loop.run_in_executor(
        get_executor(),
        _link_mentions,
        mention_data,
        concept_linker,
        top_k,
        request.semantic_types,
    )

    elapsed_ms = (time.perf_counter() - start_time) * 1000

    return LinkResponse(
        results=results,
        processing_time_ms=elapsed_ms,
    )


@router.post("/link/batch", response_model=LinkBatchResponse)
async def link_mentions_batch(request: LinkBatchRequest, req: Request) -> LinkBatchResponse:
    """
    Link multiple mentions to SNOMED-CT concepts in a single request.

    This is the batch version of /link. Use this when linking many mentions
    for better throughput - embeddings and Qdrant queries are batched.

    Accepts a simple list of mention strings (no context support in batch mode).
    For context-aware linking, use the /link endpoint with individual mentions.
    """
    start_time = time.perf_counter()

    concept_linker = getattr(req.app.state, "concept_linker", None)

    if concept_linker is None:
        raise HTTPException(
            status_code=503,
            detail="Concept linker not loaded. Check server logs.",
        )

    top_k = request.top_k or settings.top_k_candidates

    # Run blocking inference in thread pool
    loop = asyncio.get_event_loop()
    results = await loop.run_in_executor(
        get_executor(),
        _link_mentions_batch,
        request.mentions,
        concept_linker,
        top_k,
        request.semantic_types,
    )

    elapsed_ms = (time.perf_counter() - start_time) * 1000

    return LinkBatchResponse(
        results=results,
        total_items=len(request.mentions),
        processing_time_ms=elapsed_ms,
    )
