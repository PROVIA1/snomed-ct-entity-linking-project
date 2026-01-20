"""
Pydantic models for API requests and responses.
"""

from snomed_ct_linker_api.models.requests import (
    ExtractRequest,
    MentionsRequest,
    LinkRequest,
    MentionInput,
    ExtractOptions,
    # Batch requests
    TextItem,
    ExtractBatchRequest,
    MentionsBatchRequest,
    LinkBatchRequest,
)
from snomed_ct_linker_api.models.responses import (
    ExtractResponse,
    MentionsResponse,
    LinkResponse,
    LinkedEntity,
    MentionSpan,
    ConceptCandidate,
    ConceptDetail,
    HealthResponse,
    LinkResult,
    # Batch responses
    ExtractBatchItem,
    ExtractBatchResponse,
    MentionsBatchItem,
    MentionsBatchResponse,
    LinkBatchResponse,
)

__all__ = [
    # Requests
    "ExtractRequest",
    "MentionsRequest",
    "LinkRequest",
    "MentionInput",
    "ExtractOptions",
    # Batch requests
    "TextItem",
    "ExtractBatchRequest",
    "MentionsBatchRequest",
    "LinkBatchRequest",
    # Responses
    "ExtractResponse",
    "MentionsResponse",
    "LinkResponse",
    "LinkedEntity",
    "MentionSpan",
    "ConceptCandidate",
    "ConceptDetail",
    "HealthResponse",
    "LinkResult",
    # Batch responses
    "ExtractBatchItem",
    "ExtractBatchResponse",
    "MentionsBatchItem",
    "MentionsBatchResponse",
    "LinkBatchResponse",
]
