"""
Full extraction pipeline endpoint.
"""

import time

from fastapi import APIRouter

from snomed_ct_linker_api.models import ExtractRequest, ExtractResponse, LinkedEntity

router = APIRouter()


@router.post("/extract", response_model=ExtractResponse)
async def extract_entities(request: ExtractRequest) -> ExtractResponse:
    """
    Extract medical entities from clinical text and link them to SNOMED-CT concepts.

    This endpoint runs the full pipeline:
    1. Mention detection (NER) to identify medical terms
    2. Concept linking to match mentions to SNOMED-CT concepts

    Returns a list of linked entities with their positions and candidate concepts.
    """
    start_time = time.perf_counter()

    # TODO: Implement extraction pipeline
    # 1. Get mention detector from app.state
    # 2. Run mention detection (in executor for blocking call)
    # 3. Get concept linker from app.state
    # 4. Link mentions to concepts
    # 5. Build response

    entities: list[LinkedEntity] = []

    elapsed_ms = (time.perf_counter() - start_time) * 1000

    return ExtractResponse(
        entities=entities,
        processing_time_ms=elapsed_ms,
    )
