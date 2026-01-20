"""
Mention detection endpoint (NER only).
"""

import time

from fastapi import APIRouter

from snomed_ct_linker_api.models import MentionsRequest, MentionsResponse, MentionSpan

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
