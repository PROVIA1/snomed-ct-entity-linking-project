"""
Request schemas for the API.
"""

from pydantic import BaseModel, Field


class ExtractOptions(BaseModel):
    """Options for the extraction pipeline."""

    mention_model: str = Field(
        default="clinical_ner",
        description="Model to use for mention detection: 'clinical_ner', 'gliner', or 'ensemble'",
    )
    top_k_candidates: int = Field(
        default=5,
        ge=1,
        le=100,
        description="Number of candidate concepts to return per mention",
    )
    min_confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Minimum confidence threshold for mentions",
    )


class ExtractRequest(BaseModel):
    """Request body for the /extract endpoint (full pipeline)."""

    text: str = Field(
        ...,
        min_length=1,
        max_length=100000,
        description="Clinical text to process",
    )
    options: ExtractOptions = Field(
        default_factory=ExtractOptions,
        description="Processing options",
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "text": "Patient presents with chest pain and shortness of breath.",
                    "options": {
                        "mention_model": "clinical_ner",
                        "top_k_candidates": 5,
                    },
                }
            ]
        }
    }


class MentionsRequest(BaseModel):
    """Request body for the /mentions endpoint (NER only)."""

    text: str = Field(
        ...,
        min_length=1,
        max_length=100000,
        description="Clinical text to process",
    )
    model: str = Field(
        default="clinical_ner",
        description="Model to use: 'clinical_ner', 'gliner', or 'ensemble'",
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "text": "Patient has diabetes mellitus type 2.",
                    "model": "clinical_ner",
                }
            ]
        }
    }


class MentionInput(BaseModel):
    """A single mention to link to SNOMED concepts."""

    text: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="The mention text to link",
    )
    left_context: str | None = Field(
        default=None,
        max_length=500,
        description="Context before the mention (for context-aware linking)",
    )
    right_context: str | None = Field(
        default=None,
        max_length=500,
        description="Context after the mention (for context-aware linking)",
    )


class LinkRequest(BaseModel):
    """Request body for the /link endpoint (concept linking only)."""

    mentions: list[MentionInput] = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="List of mentions to link to SNOMED concepts",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=100,
        description="Number of candidate concepts per mention",
    )
    semantic_types: list[str] | None = Field(
        default=None,
        description="Optional list of semantic types to filter by (e.g., ['finding', 'disorder'])",
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "mentions": [{"text": "chest pain"}, {"text": "dyspnea"}],
                    "top_k": 5,
                },
                {
                    "mentions": [
                        {
                            "text": "chest pain",
                            "left_context": "patient presents with",
                            "right_context": "and shortness of breath",
                        }
                    ],
                    "top_k": 5,
                    "semantic_types": ["finding", "disorder"],
                },
            ]
        }
    }


# =============================================================================
# Batch Request Models
# =============================================================================


class TextItem(BaseModel):
    """A single text item in a batch request."""

    id: str | None = Field(
        default=None,
        description="Optional client-provided ID to track this item in the response",
    )
    text: str = Field(
        ...,
        min_length=1,
        max_length=100000,
        description="Clinical text to process",
    )


class ExtractBatchRequest(BaseModel):
    """Request body for the /extract/batch endpoint."""

    items: list[TextItem] = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="List of texts to process",
    )
    options: ExtractOptions = Field(
        default_factory=ExtractOptions,
        description="Processing options (applied to all items)",
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "items": [
                        {"id": "note_1", "text": "Patient has chest pain."},
                        {"id": "note_2", "text": "Diagnosed with diabetes mellitus."},
                    ],
                    "options": {"top_k_candidates": 5},
                }
            ]
        }
    }


class MentionsBatchRequest(BaseModel):
    """Request body for the /mentions/batch endpoint."""

    items: list[TextItem] = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="List of texts to process",
    )
    model: str = Field(
        default="clinical_ner",
        description="Model to use: 'clinical_ner', 'gliner', or 'ensemble'",
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "items": [
                        {"id": "note_1", "text": "Patient has chest pain."},
                        {"id": "note_2", "text": "Diagnosed with diabetes mellitus."},
                    ],
                    "model": "clinical_ner",
                }
            ]
        }
    }


class LinkBatchRequest(BaseModel):
    """Request body for the /link/batch endpoint."""

    mentions: list[str] = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="List of mention texts to link",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=100,
        description="Number of candidate concepts per mention",
    )
    semantic_types: list[str] | None = Field(
        default=None,
        description="Optional list of semantic types to filter by (e.g., ['finding', 'disorder'])",
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "mentions": ["chest pain", "dyspnea", "diabetes mellitus", "hypertension"],
                    "top_k": 5,
                }
            ]
        }
    }
