"""
Concept linking endpoint (linking only, no NER).
"""

import time

from fastapi import APIRouter

from snomed_ct_linker_api.models import LinkRequest, LinkResponse
from snomed_ct_linker_api.models.responses import LinkResult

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
