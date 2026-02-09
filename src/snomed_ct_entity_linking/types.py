from dataclasses import dataclass, field
from typing import Optional


@dataclass
class GlinerPrediction:
    start: int
    end: int
    text: str
    label: str
    score: float


@dataclass
class SnomedTerm:
    """A SNOMED CT term with its concept ID and metadata."""
    concept_id: str
    term: str
    semantic_tag: str
    desc_type_id: Optional[str] = None


@dataclass
class SnomedRelationship:
    """A SNOMED CT relationship between two concepts."""
    source_id: str
    destination_id: str
    type_id: str
    type_name: Optional[str] = None


@dataclass
class SnomedTextDefinition:
    """A SNOMED CT text definition for a concept."""
    concept_id: str
    definition: str


@dataclass
class ClinicalNote:
    """A clinical note from PhysioNet MIMIC-IV dataset."""
    note_id: str
    text: str


@dataclass
class Annotation:
    """A span annotation linking text to a SNOMED CT concept."""
    note_id: str
    start: int
    end: int
    concept_id: str
