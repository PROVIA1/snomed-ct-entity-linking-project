"""
Response schemas for the API.
"""

from pydantic import BaseModel, Field


class ConceptCandidate(BaseModel):
    """A candidate SNOMED-CT concept."""

    id: str = Field(..., description="SNOMED-CT concept ID")
    term: str = Field(..., description="Preferred term for the concept")
    score: float = Field(..., ge=0.0, le=1.0, description="Similarity score")
    semantic_tag: str | None = Field(
        None, description="Semantic tag (e.g., 'finding', 'procedure')"
    )


class LinkedEntity(BaseModel):
    """A mention linked to SNOMED-CT concepts."""

    start: int = Field(..., ge=0, description="Start character offset (inclusive)")
    end: int = Field(..., ge=0, description="End character offset (exclusive)")
    mention: str = Field(..., description="The extracted mention text")
    concept: ConceptCandidate = Field(..., description="Top-ranked concept")
    candidates: list[ConceptCandidate] = Field(
        default_factory=list,
        description="All candidate concepts ranked by score",
    )


class ExtractResponse(BaseModel):
    """Response from the /extract endpoint."""

    entities: list[LinkedEntity] = Field(
        default_factory=list,
        description="Extracted and linked entities",
    )
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")


class MentionSpan(BaseModel):
    """A detected mention span."""

    start: int = Field(..., ge=0, description="Start character offset (inclusive)")
    end: int = Field(..., ge=0, description="End character offset (exclusive)")
    text: str = Field(..., description="The mention text")
    confidence: float | None = Field(None, ge=0.0, le=1.0, description="Detection confidence")


class MentionsResponse(BaseModel):
    """Response from the /mentions endpoint."""

    mentions: list[MentionSpan] = Field(
        default_factory=list,
        description="Detected mention spans",
    )
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")


class LinkResult(BaseModel):
    """Result of linking a single mention."""

    mention: str = Field(..., description="The input mention text")
    concepts: list[ConceptCandidate] = Field(
        default_factory=list,
        description="Candidate concepts ranked by score",
    )


class LinkResponse(BaseModel):
    """Response from the /link endpoint."""

    results: list[LinkResult] = Field(
        default_factory=list,
        description="Linking results for each mention",
    )
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")


class ConceptDetail(BaseModel):
    """Detailed information about a SNOMED-CT concept."""

    id: str = Field(..., description="SNOMED-CT concept ID")
    fully_specified_name: str | None = Field(None, description="Fully specified name")
    preferred_term: str | None = Field(None, description="Preferred term")
    semantic_tag: str | None = Field(None, description="Semantic tag")
    synonyms: list[str] = Field(default_factory=list, description="Synonym terms")
    parents: list[str] = Field(default_factory=list, description="Parent concept IDs")
    children: list[str] = Field(default_factory=list, description="Child concept IDs")


class HealthResponse(BaseModel):
    """Response from the /health endpoint."""

    status: str = Field(..., description="Service status: 'healthy' or 'unhealthy'")
    models_loaded: list[str] = Field(default_factory=list, description="Loaded model names")
    qdrant_connected: bool = Field(..., description="Qdrant connection status")
    version: str = Field(..., description="API version")


# =============================================================================
# Batch Response Models
# =============================================================================


class ExtractBatchItem(BaseModel):
    """A single result item in a batch extract response."""

    id: str | None = Field(None, description="Client-provided ID (if given in request)")
    entities: list[LinkedEntity] = Field(
        default_factory=list,
        description="Extracted and linked entities for this text",
    )
    error: str | None = Field(None, description="Error message if processing failed")


class ExtractBatchResponse(BaseModel):
    """Response from the /extract/batch endpoint."""

    results: list[ExtractBatchItem] = Field(
        default_factory=list,
        description="Results for each input text",
    )
    total_items: int = Field(..., description="Total number of items processed")
    successful: int = Field(..., description="Number of successfully processed items")
    failed: int = Field(..., description="Number of failed items")
    processing_time_ms: float = Field(..., description="Total processing time in milliseconds")


class MentionsBatchItem(BaseModel):
    """A single result item in a batch mentions response."""

    id: str | None = Field(None, description="Client-provided ID (if given in request)")
    mentions: list[MentionSpan] = Field(
        default_factory=list,
        description="Detected mention spans for this text",
    )
    error: str | None = Field(None, description="Error message if processing failed")


class MentionsBatchResponse(BaseModel):
    """Response from the /mentions/batch endpoint."""

    results: list[MentionsBatchItem] = Field(
        default_factory=list,
        description="Results for each input text",
    )
    total_items: int = Field(..., description="Total number of items processed")
    successful: int = Field(..., description="Number of successfully processed items")
    failed: int = Field(..., description="Number of failed items")
    processing_time_ms: float = Field(..., description="Total processing time in milliseconds")


class LinkBatchResponse(BaseModel):
    """Response from the /link/batch endpoint."""

    results: list[LinkResult] = Field(
        default_factory=list,
        description="Linking results for each mention",
    )
    total_items: int = Field(..., description="Total number of mentions processed")
    processing_time_ms: float = Field(..., description="Total processing time in milliseconds")
