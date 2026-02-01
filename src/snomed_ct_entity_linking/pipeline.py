"""
End-to-end entity linking pipeline.

Orchestrates:
1. Mention detection (GLiNER + Aho-Corasick ensemble)
2. Post-processing (merge, cleanup, blacklist filter)
3. Concept linking (hybrid dense+sparse search)

See PRODUCTION_IMPLEMENTATION_REPORT.md for pipeline details.
"""

import time
from dataclasses import dataclass, field
from pathlib import Path

from snomed_ct_entity_linking.concept_linking.linker import ConceptLinkerService
from snomed_ct_entity_linking.concept_linking.types import ConceptMatch
from snomed_ct_entity_linking.mention_detection.cleanup import (
    DEFAULT_CLINICAL_STOPWORDS,
    MentionCleanup,
)
from snomed_ct_entity_linking.mention_detection.dictionary_spotter import (
    DictionarySpotter,
)
from snomed_ct_entity_linking.mention_detection.gliner_detector import GLiNERDetector
from snomed_ct_entity_linking.mention_detection.span_merger import (
    deduplicate_overlapping,
    merge_spans,
)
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
        use_gliner: Whether to use GLiNER detector
        use_dictionary: Whether to use dictionary spotter
        gliner_threshold: GLiNER confidence threshold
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
        use_gliner: bool = True,
        use_dictionary: bool = True,
        gliner_threshold: float = 0.5,
    ) -> None:
        self.gliner_model_path = Path(gliner_model_path) if gliner_model_path else None
        self.entity_types_path = Path(entity_types_path) if entity_types_path else None
        self.surface_forms_path = Path(surface_forms_path) if surface_forms_path else None
        self.blacklist_path = Path(blacklist_path) if blacklist_path else None
        self.bm25_encoder_path = Path(bm25_encoder_path) if bm25_encoder_path else None
        self.qdrant_url = qdrant_url
        self.qdrant_collection = qdrant_collection
        self.sapbert_model = sapbert_model
        self.use_gliner = use_gliner
        self.use_dictionary = use_dictionary
        self.gliner_threshold = gliner_threshold

        # Components (lazy loaded)
        self._gliner_detector: GLiNERDetector | None = None
        self._dictionary_spotter: DictionarySpotter | None = None
        self._mention_cleanup: MentionCleanup | None = None
        self._concept_linker: ConceptLinkerService | None = None

    def load(self) -> None:
        """Load all pipeline components."""
        # Load GLiNER detector
        if self.use_gliner and self.gliner_model_path:
            self._gliner_detector = GLiNERDetector(
                model_path=self.gliner_model_path,
                entity_types_path=self.entity_types_path,
                threshold=self.gliner_threshold,
            )
            self._gliner_detector.load()

        # Load dictionary spotter
        if self.use_dictionary and self.surface_forms_path:
            self._dictionary_spotter = DictionarySpotter(
                surface_forms=self.surface_forms_path,
                case_sensitive=False,
            )
            self._dictionary_spotter.build_automaton()

        # Load mention cleanup
        self._mention_cleanup = MentionCleanup(
            blacklist_path=self.blacklist_path,
            stopwords=DEFAULT_CLINICAL_STOPWORDS,
        )

        # Load concept linker
        self._concept_linker = ConceptLinkerService.load(
            sapbert_model=self.sapbert_model,
            bm25_encoder_path=self.bm25_encoder_path,
            qdrant_url=self.qdrant_url,
            collection_name=self.qdrant_collection,
        )

    @property
    def is_loaded(self) -> bool:
        """Check if pipeline is ready."""
        # At minimum, we need the concept linker
        if self._concept_linker is None or not self._concept_linker.is_loaded:
            return False

        # Check that at least one detector is ready
        gliner_ready = self._gliner_detector is not None and self._gliner_detector.is_loaded
        dict_ready = self._dictionary_spotter is not None and self._dictionary_spotter.is_ready

        return gliner_ready or dict_ready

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
        start_time = time.perf_counter()

        if not text or not text.strip():
            return ExtractionResult(note_id=note_id)

        # Step 1: Detect mentions from both sources
        all_mentions = self._detect_all_mentions(text)
        mentions_detected = len(all_mentions)

        if not all_mentions:
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            return ExtractionResult(
                note_id=note_id,
                mentions_detected=0,
                mentions_after_cleanup=0,
                processing_time_ms=elapsed_ms,
            )

        # Step 2: Merge and deduplicate
        merged = merge_spans(all_mentions, deduplicate=True)
        merged = deduplicate_overlapping(merged, strategy="highest_score")

        # Step 3: Cleanup (filter false positives)
        if self._mention_cleanup:
            cleanup_result = self._mention_cleanup.cleanup(merged, text)
            cleaned_mentions = cleanup_result.kept
        else:
            cleaned_mentions = merged

        mentions_after_cleanup = len(cleaned_mentions)

        if not cleaned_mentions:
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            return ExtractionResult(
                note_id=note_id,
                mentions_detected=mentions_detected,
                mentions_after_cleanup=0,
                processing_time_ms=elapsed_ms,
            )

        # Step 4: Link to concepts
        mention_texts = [m.text for m in cleaned_mentions]
        linking_results = self._concept_linker.link_batch(mention_texts, top_k=top_k)

        # Step 5: Build linked entities
        entities: list[LinkedEntity] = []
        for mention, link_result in zip(cleaned_mentions, linking_results, strict=True):
            # Get top candidate
            top_candidate = link_result.candidates[0] if link_result.candidates else None

            entity = LinkedEntity(
                start=mention.start,
                end=mention.end,
                mention=mention.text,
                concept_id=top_candidate.concept_id if top_candidate else None,
                concept_term=top_candidate.term if top_candidate else None,
                concept_score=top_candidate.score if top_candidate else None,
                semantic_tag=top_candidate.semantic_tag if top_candidate else None,
                candidates=link_result.candidates,
            )
            entities.append(entity)

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        return ExtractionResult(
            note_id=note_id,
            entities=entities,
            mentions_detected=mentions_detected,
            mentions_after_cleanup=mentions_after_cleanup,
            processing_time_ms=elapsed_ms,
        )

    def _detect_all_mentions(self, text: str) -> list[DetectedMention]:
        """Detect mentions from all configured sources."""
        all_mentions: list[DetectedMention] = []

        # GLiNER detection
        if self._gliner_detector and self._gliner_detector.is_loaded:
            gliner_mentions = self._gliner_detector.detect(text)
            all_mentions.extend(gliner_mentions)

        # Dictionary spotting
        if self._dictionary_spotter and self._dictionary_spotter.is_ready:
            dict_mentions = self._dictionary_spotter.spot(text)
            all_mentions.extend(dict_mentions)

        return all_mentions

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
        if note_ids is None:
            note_ids = [None] * len(texts)

        results = []
        for text, note_id in zip(texts, note_ids, strict=True):
            result = self.extract(text, note_id=note_id, top_k=top_k)
            results.append(result)

        return results

    def detect_mentions(self, text: str) -> list[DetectedMention]:
        """
        Run only mention detection (no linking).

        Args:
            text: Clinical text to process

        Returns:
            List of detected mentions
        """
        if not text or not text.strip():
            return []

        # Detect from all sources
        all_mentions = self._detect_all_mentions(text)

        # Merge and deduplicate
        merged = merge_spans(all_mentions, deduplicate=True)
        merged = deduplicate_overlapping(merged, strategy="highest_score")

        # Cleanup
        if self._mention_cleanup:
            cleanup_result = self._mention_cleanup.cleanup(merged, text)
            return cleanup_result.kept

        return merged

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
        if not self._concept_linker or not self._concept_linker.is_loaded:
            raise RuntimeError("Concept linker not loaded. Call load() first.")

        if not mentions:
            return []

        results = self._concept_linker.link_batch(mentions, top_k=top_k)
        return [r.candidates for r in results]
