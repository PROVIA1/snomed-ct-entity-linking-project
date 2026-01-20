"""
Full extraction pipeline endpoint.
"""

import time

from fastapi import APIRouter

from snomed_ct_linker_api.models import (
    ExtractBatchItem,
    ExtractBatchRequest,
    ExtractBatchResponse,
    ExtractRequest,
    ExtractResponse,
    LinkedEntity,
)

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


@router.post("/extract/batch", response_model=ExtractBatchResponse)
async def extract_entities_batch(request: ExtractBatchRequest) -> ExtractBatchResponse:
    """
    Extract medical entities from multiple clinical texts in a single request.

    This is the batch version of /extract. Use this when processing multiple
    documents for better throughput.

    Each item can have an optional `id` field that will be echoed back in the
    response for easy tracking.
    """
    start_time = time.perf_counter()

    # TODO: Implement batch extraction pipeline
    # 1. Get services from app.state
    # 2. Process all texts (can batch NER inference for efficiency)
    # 3. Batch embed mentions and query Qdrant
    # 4. Build response

    results: list[ExtractBatchItem] = []
    successful = 0
    failed = 0

    for item in request.items:
        try:
            # TODO: Process each item
            entities: list[LinkedEntity] = []
            results.append(ExtractBatchItem(id=item.id, entities=entities))
            successful += 1
        except Exception as e:
            results.append(ExtractBatchItem(id=item.id, entities=[], error=str(e)))
            failed += 1

    elapsed_ms = (time.perf_counter() - start_time) * 1000

    return ExtractBatchResponse(
        results=results,
        total_items=len(request.items),
        successful=successful,
        failed=failed,
        processing_time_ms=elapsed_ms,
    )
