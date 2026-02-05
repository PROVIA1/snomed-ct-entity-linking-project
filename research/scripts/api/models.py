"""
Pydantic models for API request/response validation.
"""
from typing import List, Optional

from pydantic import BaseModel, Field


class ExtractionRequest(BaseModel):
    """Request body for entity extraction."""

    text: str = Field(
        ...,
        min_length=1,
        max_length=50000,
        description="Clinical text to extract entities from",
        examples=["Patient has chest pain and fever"],
    )
    top_k: Optional[int] = Field(
        default=10,
        ge=1,
        le=100,
        description="Number of SNOMED candidates per entity",
    )


class SnomedCandidate(BaseModel):
    """A SNOMED CT concept candidate."""

    concept_id: str
    score: float
    term: str
    fsn: str
    semantic_tag: Optional[str] = None


class ExtractedEntity(BaseModel):
    """An extracted entity with SNOMED candidates."""

    mention: str
    type: str
    start: int
    end: int
    candidates: List[SnomedCandidate]


class ExtractionResponse(BaseModel):
    """Response containing extracted entities."""

    entities: List[ExtractedEntity]
    text: str
    processing_time_ms: float


class HealthResponse(BaseModel):
    """Health check response."""

    status: str  # "healthy", "starting", or "unhealthy"
    qdrant_connected: bool
    models_loaded: bool
    version: str


# Hierarchy models

class ConceptInfo(BaseModel):
    """Basic SNOMED concept information."""

    concept_id: str
    term: str
    fsn: str


class RelationshipTarget(BaseModel):
    """Target of a SNOMED relationship."""

    concept_id: str
    term: str
    fsn: str


class ConceptRelationship(BaseModel):
    """A non-is-a relationship between concepts."""

    type: str
    type_id: str
    target: RelationshipTarget


class HierarchyResponse(BaseModel):
    """Response containing concept hierarchy."""

    concept: ConceptInfo
    parents: List[ConceptInfo]
    children: List[ConceptInfo]
    children_truncated: bool = False
    relationships: List[ConceptRelationship]
