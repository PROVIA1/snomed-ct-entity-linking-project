"""Pydantic request/response models for the Entity Linking API."""

from pydantic import BaseModel, Field


# =============================================================================
# Request Models
# =============================================================================


class LinkRequest(BaseModel):
    """Request to link mentions in a single clinical note."""

    note_id: str = Field(..., description="Unique identifier for the note")
    text: str = Field(..., description="Clinical note text content")


class LinkBatchRequest(BaseModel):
    """Request to link mentions in multiple clinical notes."""

    notes: list[LinkRequest] = Field(..., description="List of notes to process")


class LinkTextRequest(BaseModel):
    """Request to link a single term/phrase (no context)."""

    text: str = Field(..., description="Term or phrase to link")
    topk: int = Field(default=10, ge=1, le=100, description="Number of candidates to return")


# =============================================================================
# Response Models
# =============================================================================


class CandidateResponse(BaseModel):
    """A candidate SNOMED concept for a mention."""

    concept_id: str = Field(..., description="SNOMED CT concept ID")
    score: float = Field(..., description="Similarity score (0-1)")
    matched_term: str = Field(..., description="Term in index that matched")
    semantic_tag: str | None = Field(None, description="SNOMED semantic tag")
    source: str = Field(default="snomed", description="Source of the indexed term")


class LinkedSpan(BaseModel):
    """A detected mention span with linked SNOMED candidates."""

    start: int = Field(..., description="Start character offset")
    end: int = Field(..., description="End character offset")
    mention: str = Field(..., description="Extracted mention text")
    candidates: list[CandidateResponse] = Field(
        default_factory=list,
        description="Ranked list of SNOMED concept candidates",
    )
    source: str = Field(default="", description="Detection source (gliner, aho, etc.)")


class LinkResponse(BaseModel):
    """Response for a single note linking request."""

    note_id: str = Field(..., description="Note identifier from request")
    spans: list[LinkedSpan] = Field(
        default_factory=list,
        description="Detected and linked mention spans",
    )


class LinkTextResponse(BaseModel):
    """Response for single term linking request."""

    text: str = Field(..., description="Input text from request")
    candidates: list[CandidateResponse] = Field(
        default_factory=list,
        description="Ranked list of SNOMED concept candidates",
    )


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = Field(default="ok", description="Service status")
    models_loaded: bool = Field(..., description="Whether all models are loaded")


class ErrorResponse(BaseModel):
    """Error response model."""

    error: str = Field(..., description="Error message")
    detail: str | None = Field(None, description="Additional error details")
