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


@dataclass
class FilteredSpan:
    """A span prediction with optional filter metadata.

    Used for tracking spans through the preprocessing pipeline,
    including why a span was dropped during filtering.

    Attributes:
        note_id: Identifier of the source clinical note.
        start: Start character offset in the note.
        end: End character offset in the note (exclusive).
        text: The span text content.
        source: Source of the prediction (e.g., "gliner", "aho-corasick").
        graph_type: Semantic type/label for the span.
        score: Confidence score from the detector (0.0-1.0).
        drop_reason: If filtered out, the reason why (None if kept).
    """
    note_id: str
    start: int
    end: int
    text: str
    source: str = ""
    graph_type: str = ""
    score: float = 0.0
    drop_reason: Optional[str] = None


@dataclass
class TermStats:
    """Precision statistics for a term in the training set.

    Used during blacklist generation to track how often a term
    correctly matches gold annotations vs. produces false positives.

    Attributes:
        term: The normalized term string (lowercase, stripped).
        true_positives: Count of spans matching gold annotations.
        false_positives: Count of spans not matching any gold annotation.
        precision: TP / (TP + FP), or 0.0 if no occurrences.
    """
    term: str
    true_positives: int
    false_positives: int
    precision: float


# =============================================================================
# Stage 2: Entity Linking Types
# =============================================================================


@dataclass
class LinkingCandidate:
    """A candidate SNOMED concept for a mention.

    Represents a single candidate concept returned from vector search,
    with similarity score and metadata about the match.

    Attributes:
        concept_id: SNOMED CT concept identifier.
        score: Cosine similarity score from vector search (0.0-1.0).
        matched_term: The term in the index that matched.
        semantic_tag: SNOMED semantic tag (e.g., "disorder", "finding").
        source: Source of the indexed term (e.g., "snomed", "train_prototype").
    """
    concept_id: str
    score: float
    matched_term: str
    semantic_tag: Optional[str] = None
    source: str = "snomed"


@dataclass
class LinkedMention:
    """A mention linked to SNOMED concepts.

    Represents a detected mention span with its candidate concept mappings.

    Attributes:
        note_id: Identifier of the source clinical note.
        start: Start character offset in the note.
        end: End character offset in the note (exclusive).
        mention: The mention text.
        candidates: Ranked list of candidate SNOMED concepts.
        section: Clinical note section containing the mention (if detected).
        context_used: Whether surrounding context was used for encoding.
    """
    note_id: str
    start: int
    end: int
    mention: str
    candidates: list[LinkingCandidate] = field(default_factory=list)
    section: Optional[str] = None
    context_used: bool = False


@dataclass
class IndexedTerm:
    """A term prepared for vector indexing.

    Represents a single entry to be encoded and stored in the vector index.
    Can include surrounding context for training prototypes.

    Attributes:
        concept_id: SNOMED CT concept identifier.
        term: The term text to encode.
        left_ctx: Left context (for KRISSBERT encoding).
        right_ctx: Right context (for KRISSBERT encoding).
        semantic_tag: SNOMED semantic tag.
        source: Source of the term (e.g., "snomed", "train_prototype", "athena_omop").
        section: Clinical note section (for training prototypes).
    """
    concept_id: str
    term: str
    left_ctx: str = ""
    right_ctx: str = ""
    semantic_tag: Optional[str] = None
    source: str = "snomed"
    section: Optional[str] = None
