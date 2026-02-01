"""
Pydantic models for API requests and responses.
"""

from snomed_ct_entity_linking.api.models.requests import (
    ExtractBatchRequest,
    ExtractOptions,
    ExtractRequest,
    LinkBatchRequest,
    LinkRequest,
    MentionInput,
    MentionsBatchRequest,
    MentionsRequest,
    # Batch requests
    TextItem,
)
from snomed_ct_entity_linking.api.models.responses import (
    ConceptCandidate,
    ConceptDetail,
    # Batch responses
    ExtractBatchItem,
    ExtractBatchResponse,
    ExtractResponse,
    HealthResponse,
    LinkBatchResponse,
    LinkedEntity,
    LinkResponse,
    LinkResult,
    MentionsBatchItem,
    MentionsBatchResponse,
    MentionSpan,
    MentionsResponse,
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
