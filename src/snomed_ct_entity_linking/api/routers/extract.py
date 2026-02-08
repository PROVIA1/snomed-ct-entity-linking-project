"""
Full extraction pipeline endpoint.

Runs the complete entity linking pipeline:
1. Mention detection (GLiNER + Aho-Corasick ensemble)
2. Post-processing (merge, cleanup, blacklist filter)
3. Concept linking (hybrid dense+sparse search)
"""

import asyncio
import time

from fastapi import APIRouter, HTTPException, Request

from snomed_ct_entity_linking.api.main import get_executor
from snomed_ct_entity_linking.api.models import (
    ConceptCandidate,
    ExtractBatchItem,
    ExtractBatchRequest,
    ExtractBatchResponse,
    ExtractRequest,
    ExtractResponse,
    LinkedEntity,
)

router = APIRouter()


def _convert_to_api_entity(entity) -> LinkedEntity:
    """Convert pipeline LinkedEntity to API LinkedEntity."""
    # Build top concept
    top_concept = ConceptCandidate(
        id=entity.concept_id or "",
        term=entity.concept_term or "",
        score=entity.concept_score or 0.0,
        semantic_tag=entity.semantic_tag,
    )

    # Build candidates list
    candidates = [
        ConceptCandidate(
            id=c.concept_id,
            term=c.term,
            score=c.score,
            semantic_tag=c.semantic_tag,
        )
        for c in entity.candidates
    ]

    return LinkedEntity(
        start=entity.start,
        end=entity.end,
        mention=entity.mention,
        concept=top_concept,
        candidates=candidates,
    )


@router.post("/extract", response_model=ExtractResponse)
async def extract_entities(
    request: ExtractRequest,
    req: Request,
    no_context: bool = False,
) -> ExtractResponse:
    """
    Extract medical entities from clinical text and link them to SNOMED-CT concepts.

    This endpoint runs the full pipeline:
    1. Mention detection (GLiNER + Aho-Corasick ensemble)
    2. Concept linking (KRISSBERT dense search)

    Args:
        no_context: If true, disables context-aware linking (uses mention only).
                   Default is false (context is used for better disambiguation).

    Returns a list of linked entities with their positions and candidate concepts.
    """
    pipeline = req.app.state.pipeline

    if pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="Entity linking pipeline not loaded. Check server configuration.",
        )

    executor = get_executor()
    loop = asyncio.get_event_loop()

    # Run extraction in thread pool (blocking operation)
    result = await loop.run_in_executor(
        executor,
        lambda: pipeline.extract(
            text=request.text,
            top_k=request.options.top_k_candidates,
            use_context=not no_context,
        ),
    )

    # Convert to API response format
    entities = [_convert_to_api_entity(e) for e in result.entities]

    return ExtractResponse(
        entities=entities,
        processing_time_ms=result.processing_time_ms or 0.0,
    )


@router.post("/extract/batch", response_model=ExtractBatchResponse)
async def extract_entities_batch(
    request: ExtractBatchRequest,
    req: Request,
    no_context: bool = False,
) -> ExtractBatchResponse:
    """
    Extract medical entities from multiple clinical texts in a single request.

    Args:
        no_context: If true, disables context-aware linking (uses mention only).
                   Default is false (context is used for better disambiguation).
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
    use_context = not no_context

    results: list[ExtractBatchItem] = []
    successful = 0
    failed = 0

    for item in request.items:
        try:
            # Run extraction in thread pool
            result = await loop.run_in_executor(
                executor,
                lambda text=item.text: pipeline.extract(
                    text=text,
                    top_k=request.options.top_k_candidates,
                    use_context=use_context,
                ),
            )

            entities = [_convert_to_api_entity(e) for e in result.entities]
            results.append(
                ExtractBatchItem(
                    id=item.id,
                    entities=entities,
                    error=None,
                )
            )
            successful += 1

        except Exception as e:
            results.append(
                ExtractBatchItem(
                    id=item.id,
                    entities=[],
                    error=str(e),
                )
            )
            failed += 1

    elapsed_ms = (time.perf_counter() - start_time) * 1000

    return ExtractBatchResponse(
        results=results,
        total_items=len(request.items),
        successful=successful,
        failed=failed,
        processing_time_ms=elapsed_ms,
    )
