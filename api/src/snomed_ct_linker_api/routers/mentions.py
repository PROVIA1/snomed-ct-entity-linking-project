"""
Mention detection endpoint (NER only).
"""

import time

from fastapi import APIRouter

from snomed_ct_linker_api.models import (
    MentionsBatchItem,
    MentionsBatchRequest,
    MentionsBatchResponse,
    MentionSpan,
    MentionsRequest,
    MentionsResponse,
)

router = APIRouter()


@router.post("/mentions", response_model=MentionsResponse)
async def detect_mentions(request: MentionsRequest) -> MentionsResponse:
    """
    Detect medical entity mentions in clinical text.

    This endpoint runs only the NER stage without concept linking.
    Useful for analyzing mention detection performance or when
    you want to handle linking separately.

    Returns character-level spans of detected medical mentions.
    """
    start_time = time.perf_counter()

    # TODO: Implement mention detection
    # 1. Get mention detector from app.state based on request.model
    # 2. Run NER inference (in executor for blocking call)
    # 3. Convert predictions to MentionSpan objects

    mentions: list[MentionSpan] = []

    elapsed_ms = (time.perf_counter() - start_time) * 1000

    return MentionsResponse(
        mentions=mentions,
        processing_time_ms=elapsed_ms,
    )


@router.post("/mentions/batch", response_model=MentionsBatchResponse)
async def detect_mentions_batch(request: MentionsBatchRequest) -> MentionsBatchResponse:
    """
    Detect medical entity mentions in multiple clinical texts.

    This is the batch version of /mentions. Use this when processing multiple
    documents for better throughput.

    Each item can have an optional `id` field that will be echoed back in the
    response for easy tracking.
    """
    start_time = time.perf_counter()

    # TODO: Implement batch mention detection
    # 1. Get mention detector from app.state
    # 2. Batch process all texts for efficient GPU utilization
    # 3. Build response

    results: list[MentionsBatchItem] = []
    successful = 0
    failed = 0

    for item in request.items:
        try:
            # TODO: Process each item
            mentions: list[MentionSpan] = []
            results.append(MentionsBatchItem(id=item.id, mentions=mentions))
            successful += 1
        except Exception as e:
            results.append(MentionsBatchItem(id=item.id, mentions=[], error=str(e)))
            failed += 1

    elapsed_ms = (time.perf_counter() - start_time) * 1000

    return MentionsBatchResponse(
        results=results,
        total_items=len(request.items),
        successful=successful,
        failed=failed,
        processing_time_ms=elapsed_ms,
    )
