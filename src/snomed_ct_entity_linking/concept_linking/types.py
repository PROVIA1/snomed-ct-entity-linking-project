"""
Data types for concept linking.
"""

from dataclasses import dataclass, field


@dataclass
class ConceptMatch:
    """A matched SNOMED-CT concept."""

    concept_id: str
    term: str
    score: float
    semantic_tag: str | None = None
    source: str | None = None  # "snomed", "train_data", "athena_omop"
    matched_term: str | None = None  # The synonym that matched (may differ from term)


@dataclass
class LinkingResult:
    """Result of linking a single mention."""

    mention: str
    candidates: list[ConceptMatch] = field(default_factory=list)

    @property
    def top_concept(self) -> ConceptMatch | None:
        """Get the top-ranked concept, or None if no candidates."""
        return self.candidates[0] if self.candidates else None

    @property
    def top_concept_id(self) -> str | None:
        """Get the top-ranked concept ID, or None if no candidates."""
        return self.candidates[0].concept_id if self.candidates else None
