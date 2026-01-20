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

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "mentions": [{"text": "chest pain"}, {"text": "dyspnea"}],
                    "top_k": 5,
                }
            ]
        }
    }
