"""
Full extraction pipeline endpoint.

TODO: Implement end-to-end pipeline (mentions + linking).
See PRODUCTION_IMPLEMENTATION_REPORT.md for details.
"""

from fastapi import APIRouter, HTTPException

from snomed_ct_entity_linking.api.models import (
    ExtractBatchRequest,
    ExtractBatchResponse,
    ExtractRequest,
    ExtractResponse,
)

router = APIRouter()


@router.post("/extract", response_model=ExtractResponse)
async def extract_entities(_request: ExtractRequest) -> ExtractResponse:
    """
    Extract medical entities from clinical text and link them to SNOMED-CT concepts.

    This endpoint runs the full pipeline:
    1. Mention detection (GLiNER + Aho-Corasick ensemble)
    2. Concept linking (hybrid dense+sparse search)

    Returns a list of linked entities with their positions and candidate concepts.
    """
    raise HTTPException(
        status_code=501,
        detail="Extraction pipeline not implemented. See PRODUCTION_IMPLEMENTATION_REPORT.md",
    )


@router.post("/extract/batch", response_model=ExtractBatchResponse)
async def extract_entities_batch(_request: ExtractBatchRequest) -> ExtractBatchResponse:
    """
    Extract medical entities from multiple clinical texts in a single request.
    """
    raise HTTPException(
        status_code=501,
        detail="Extraction pipeline not implemented. See PRODUCTION_IMPLEMENTATION_REPORT.md",
    )
