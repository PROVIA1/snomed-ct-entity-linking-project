"""
Concept linking endpoint (linking only, no NER).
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
    mentions: list[str], concept_linker, top_k: int
) -> list[LinkResult]:
    """
    Link mentions to SNOMED-CT concepts (blocking).

    Args:
        mentions: List of mention texts
        concept_linker: ConceptLinkerService instance
        top_k: Number of candidates per mention

    Returns:
        List of linking results
    """
    linking_results = concept_linker.link_batch(mentions, top_k=top_k)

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

    Returns candidate concepts for each input mention, ranked by similarity.
    """
    start_time = time.perf_counter()

    concept_linker = getattr(req.app.state, "concept_linker", None)

    if concept_linker is None:
        raise HTTPException(
            status_code=503,
            detail="Concept linker not loaded. Check server logs.",
        )

    # Extract mention texts
    mention_texts = [m.text for m in request.mentions]
    top_k = request.top_k or settings.top_k_candidates

    # Run blocking inference in thread pool
    loop = asyncio.get_event_loop()
    results = await loop.run_in_executor(
        get_executor(),
        _link_mentions,
        mention_texts,
        concept_linker,
        top_k,
    )

    elapsed_ms = (time.perf_counter() - start_time) * 1000

    return LinkResponse(
        results=results,
        processing_time_ms=elapsed_ms,
    )


@router.post("/link/batch", response_model=LinkBatchResponse)
async def link_mentions_batch(
    request: LinkBatchRequest, req: Request
) -> LinkBatchResponse:
    """
    Link multiple mentions to SNOMED-CT concepts in a single request.

    This is the batch version of /link. Use this when linking many mentions
    for better throughput - embeddings and Qdrant queries are batched.

    Accepts a simple list of mention strings (no need for objects).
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
        _link_mentions,
        request.mentions,
        concept_linker,
        top_k,
    )

    elapsed_ms = (time.perf_counter() - start_time) * 1000

    return LinkBatchResponse(
        results=results,
        total_items=len(request.mentions),
        processing_time_ms=elapsed_ms,
    )
