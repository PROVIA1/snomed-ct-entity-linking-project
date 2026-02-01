"""
Mention detection endpoint.

Runs mention detection only (no concept linking).
Uses GLiNER + Aho-Corasick ensemble with cleanup filtering.
"""

import asyncio
import time

from fastapi import APIRouter, HTTPException, Request

from snomed_ct_entity_linking.api.main import get_executor
from snomed_ct_entity_linking.api.models import (
    MentionsBatchItem,
    MentionsBatchRequest,
    MentionsBatchResponse,
    MentionSpan,
    MentionsRequest,
    MentionsResponse,
)

router = APIRouter()


@router.post("/mentions", response_model=MentionsResponse)
async def detect_mentions(request: MentionsRequest, req: Request) -> MentionsResponse:
    """
    Detect medical entity mentions in clinical text.

    Returns character-level spans of detected medical mentions.
    """
    pipeline = req.app.state.pipeline

    if pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="Entity linking pipeline not loaded. Check server configuration.",
        )

    executor = get_executor()
    loop = asyncio.get_event_loop()

    start_time = time.perf_counter()

    # Run mention detection in thread pool (blocking operation)
    mentions = await loop.run_in_executor(
        executor,
        lambda: pipeline.detect_mentions(text=request.text),
    )

    elapsed_ms = (time.perf_counter() - start_time) * 1000

    # Convert to API response format
    mention_spans = [
        MentionSpan(
            start=m.start,
            end=m.end,
            text=m.text,
            confidence=m.score,
        )
        for m in mentions
    ]

    return MentionsResponse(
        mentions=mention_spans,
        processing_time_ms=elapsed_ms,
    )


@router.post("/mentions/batch", response_model=MentionsBatchResponse)
async def detect_mentions_batch(
    request: MentionsBatchRequest, req: Request
) -> MentionsBatchResponse:
    """
    Detect medical entity mentions in multiple clinical texts.
    """
    pipeline = req.app.state.pipeline

    if pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="Entity linking pipeline not loaded. Check server configuration.",
        )

    start_time = time.perf_counter()
    executor = get_executor()
    loop = asyncio.get_event_loop()

    results: list[MentionsBatchItem] = []
    successful = 0
    failed = 0

    for item in request.items:
        try:
            # Run mention detection in thread pool
            mentions = await loop.run_in_executor(
                executor,
                lambda text=item.text: pipeline.detect_mentions(text=text),
            )

            mention_spans = [
                MentionSpan(
                    start=m.start,
                    end=m.end,
                    text=m.text,
                    confidence=m.score,
                )
                for m in mentions
            ]

            results.append(
                MentionsBatchItem(
                    id=item.id,
                    mentions=mention_spans,
                    error=None,
                )
            )
            successful += 1

        except Exception as e:
            results.append(
                MentionsBatchItem(
                    id=item.id,
                    mentions=[],
                    error=str(e),
                )
            )
            failed += 1

    elapsed_ms = (time.perf_counter() - start_time) * 1000

    return MentionsBatchResponse(
        results=results,
        total_items=len(request.items),
        successful=successful,
        failed=failed,
        processing_time_ms=elapsed_ms,
    )
