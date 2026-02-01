"""
Mention detection endpoint.

TODO: Implement GLiNER + Aho-Corasick ensemble.
See PRODUCTION_IMPLEMENTATION_REPORT.md for details.
"""

from fastapi import APIRouter, HTTPException

from snomed_ct_entity_linking.api.models import (
    MentionsBatchRequest,
    MentionsBatchResponse,
    MentionsRequest,
    MentionsResponse,
)

router = APIRouter()


@router.post("/mentions", response_model=MentionsResponse)
async def detect_mentions(_request: MentionsRequest) -> MentionsResponse:
    """
    Detect medical entity mentions in clinical text.

    Returns character-level spans of detected medical mentions.
    """
    raise HTTPException(
        status_code=501,
        detail="Mention detection not implemented. See PRODUCTION_IMPLEMENTATION_REPORT.md",
    )


@router.post("/mentions/batch", response_model=MentionsBatchResponse)
async def detect_mentions_batch(_request: MentionsBatchRequest) -> MentionsBatchResponse:
    """
    Detect medical entity mentions in multiple clinical texts.
    """
    raise HTTPException(
        status_code=501,
        detail="Mention detection not implemented. See PRODUCTION_IMPLEMENTATION_REPORT.md",
    )
