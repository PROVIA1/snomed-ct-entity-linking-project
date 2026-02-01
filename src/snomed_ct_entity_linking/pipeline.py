"""
End-to-end entity linking pipeline.

Orchestrates:
1. Mention detection (GLiNER + Aho-Corasick ensemble)
2. Post-processing (merge, cleanup, blacklist filter)
3. Concept linking (hybrid dense+sparse search)

See PRODUCTION_IMPLEMENTATION_REPORT.md for pipeline details.
"""

from dataclasses import dataclass, field
from pathlib import Path

from snomed_ct_entity_linking.concept_linking.types import ConceptMatch
from snomed_ct_entity_linking.mention_detection.types import DetectedMention


@dataclass
class LinkedEntity:
    """A fully linked entity with mention span and SNOMED concept."""

    start: int
    end: int
    mention: str
    concept_id: str | None
    concept_term: str | None
    concept_score: float | None
    semantic_tag: str | None = None
    candidates: list[ConceptMatch] = field(default_factory=list)


@dataclass
class ExtractionResult:
    """Result of running the full extraction pipeline on a document."""

    note_id: str | None
    entities: list[LinkedEntity] = field(default_factory=list)
    mentions_detected: int = 0
    mentions_after_cleanup: int = 0
    processing_time_ms: float | None = None


class EntityLinkingPipeline:
    """
    End-to-end pipeline for SNOMED-CT entity linking.

    Combines mention detection, cleanup, and concept linking.

    Args:
        gliner_model_path: Path to GLiNER model directory
        entity_types_path: Path to entity_types.json
        surface_forms_path: Path to surface forms for dictionary spotter
        blacklist_path: Path to blacklist JSON
        bm25_encoder_path: Path to BM25 encoder pickle
        qdrant_url: Qdrant server URL
        qdrant_collection: Qdrant collection name
        sapbert_model: SapBERT model name or path
    """

    def __init__(
        self,
        gliner_model_path: str | Path | None = None,
        entity_types_path: str | Path | None = None,
        surface_forms_path: str | Path | None = None,
        blacklist_path: str | Path | None = None,
        bm25_encoder_path: str | Path | None = None,
        qdrant_url: str = "http://localhost:6333",
        qdrant_collection: str = "snomed_terms_sapbert_hybrid",
        sapbert_model: str = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext",
    ) -> None:
        self.gliner_model_path = Path(gliner_model_path) if gliner_model_path else None
        self.entity_types_path = Path(entity_types_path) if entity_types_path else None
        self.surface_forms_path = (
            Path(surface_forms_path) if surface_forms_path else None
        )
        self.blacklist_path = Path(blacklist_path) if blacklist_path else None
        self.bm25_encoder_path = Path(bm25_encoder_path) if bm25_encoder_path else None
        self.qdrant_url = qdrant_url
        self.qdrant_collection = qdrant_collection
        self.sapbert_model = sapbert_model

        # Components (lazy loaded)
        self._gliner_detector = None
        self._dictionary_spotter = None
        self._mention_cleanup = None
        self._concept_linker = None

    def load(self) -> None:
        """Load all pipeline components."""
        raise NotImplementedError("TODO: Implement pipeline loading")

    @property
    def is_loaded(self) -> bool:
        """Check if pipeline is ready."""
        raise NotImplementedError("TODO: Implement is_loaded check")

    def extract(
        self,
        text: str,
        note_id: str | None = None,
        top_k: int = 5,
    ) -> ExtractionResult:
        """
        Run the full extraction pipeline on a document.

        Args:
            text: Clinical text to process
            note_id: Optional document identifier
            top_k: Number of concept candidates to return

        Returns:
            ExtractionResult with linked entities
        """
        raise NotImplementedError("TODO: Implement extraction pipeline")

    def extract_batch(
        self,
        texts: list[str],
        note_ids: list[str] | None = None,
        top_k: int = 5,
    ) -> list[ExtractionResult]:
        """
        Run the full extraction pipeline on multiple documents.

        Args:
            texts: List of clinical texts
            note_ids: Optional list of document identifiers
            top_k: Number of concept candidates to return

        Returns:
            List of ExtractionResult objects
        """
        raise NotImplementedError("TODO: Implement batch extraction")

    def detect_mentions(self, text: str) -> list[DetectedMention]:
        """
        Run only mention detection (no linking).

        Args:
            text: Clinical text to process

        Returns:
            List of detected mentions
        """
        raise NotImplementedError("TODO: Implement mention detection")

    def link_mentions(
        self,
        mentions: list[str],
        top_k: int = 5,
    ) -> list[list[ConceptMatch]]:
        """
        Run only concept linking on pre-detected mentions.

        Args:
            mentions: List of mention texts
            top_k: Number of candidates per mention

        Returns:
            List of candidate lists, one per mention
        """
        raise NotImplementedError("TODO: Implement concept linking")
