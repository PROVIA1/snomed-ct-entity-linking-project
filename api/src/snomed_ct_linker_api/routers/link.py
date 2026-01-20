"""
Concept linking endpoint (linking only, no NER).
"""

import time

from fastapi import APIRouter

from snomed_ct_linker_api.models import (
    LinkBatchRequest,
    LinkBatchResponse,
    LinkRequest,
    LinkResponse,
    LinkResult,
)

router = APIRouter()


@router.post("/link", response_model=LinkResponse)
async def link_mentions(request: LinkRequest) -> LinkResponse:
    """
    Link pre-identified mentions to SNOMED-CT concepts.

    This endpoint runs only the concept linking stage.
    Use this when you already have extracted mentions and want
    to find matching SNOMED-CT concepts.

    Returns candidate concepts for each input mention, ranked by similarity.
    """
    start_time = time.perf_counter()

    # TODO: Implement concept linking
    # 1. Get concept linker from app.state
    # 2. Extract mention texts from request
    # 3. Run embedding + Qdrant search (async)
    # 4. Build response with candidates

    results: list[LinkResult] = []

    elapsed_ms = (time.perf_counter() - start_time) * 1000

    return LinkResponse(
        results=results,
        processing_time_ms=elapsed_ms,
    )


@router.post("/link/batch", response_model=LinkBatchResponse)
async def link_mentions_batch(request: LinkBatchRequest) -> LinkBatchResponse:
    """
    Link multiple mentions to SNOMED-CT concepts in a single request.

    This is the batch version of /link. Use this when linking many mentions
    for better throughput - embeddings and Qdrant queries are batched.

    Accepts a simple list of mention strings (no need for objects).
    """
    start_time = time.perf_counter()

    # TODO: Implement batch concept linking
    # 1. Get concept linker from app.state
    # 2. Batch embed all mentions
    # 3. Batch query Qdrant
    # 4. Build response

    results: list[LinkResult] = []

    for mention_text in request.mentions:
        # TODO: Process each mention
        results.append(LinkResult(mention=mention_text, concepts=[]))

    elapsed_ms = (time.perf_counter() - start_time) * 1000

    return LinkBatchResponse(
        results=results,
        total_items=len(request.mentions),
        processing_time_ms=elapsed_ms,
    )
