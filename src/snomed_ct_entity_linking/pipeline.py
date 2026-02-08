"""
End-to-end entity linking pipeline.

Orchestrates:
1. Mention detection (GLiNER + Aho-Corasick ensemble)
2. Post-processing (merge, cleanup, blacklist filter)
3. Concept linking (KRISSBERT dense search with context)
"""

import time
from dataclasses import dataclass, field
from pathlib import Path

from snomed_ct_entity_linking.concept_linking.linker import ConceptLinkerService
from snomed_ct_entity_linking.concept_linking.types import ConceptMatch
from snomed_ct_entity_linking.config import get_config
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

    Combines mention detection, cleanup, and KRISSBERT concept linking.
    All parameters default to values from config.yaml.

    Args:
        gliner_model_path: Path to GLiNER model directory
        entity_types_path: Path to entity_types.json
        surface_forms_path: Path to surface forms for dictionary spotter
        blacklist_path: Path to blacklist JSON
        qdrant_url: Qdrant server URL
        qdrant_collection: Qdrant collection name
        model_name: KRISSBERT model name or path
        use_gliner: Whether to use GLiNER detector
        use_dictionary: Whether to use dictionary spotter
        gliner_threshold: GLiNER confidence threshold
        use_context: Whether to use context window for linking
    """

    def __init__(
        self,
        gliner_model_path: str | Path | None = None,
        entity_types_path: str | Path | None = None,
        surface_forms_path: str | Path | None = None,
        blacklist_path: str | Path | None = None,
        qdrant_url: str | None = None,
        qdrant_collection: str | None = None,
        model_name: str | None = None,
        use_gliner: bool | None = None,
        use_dictionary: bool | None = None,
        gliner_threshold: float | None = None,
        use_context: bool | None = None,
    ) -> None:
        config = get_config()

        # Apply config defaults
        self.gliner_model_path = (
            Path(gliner_model_path)
            if gliner_model_path
            else (Path(config.models.gliner_path) if config.models.gliner_path else None)
        )
        self.entity_types_path = (
            Path(entity_types_path)
            if entity_types_path
            else (
                Path(config.models.entity_types_path) if config.models.entity_types_path else None
            )
        )
        self.surface_forms_path = (
            Path(surface_forms_path)
            if surface_forms_path
            else (
                Path(config.pipeline.surface_forms_path)
                if config.pipeline.surface_forms_path
                else None
            )
        )
        self.blacklist_path = (
            Path(blacklist_path)
            if blacklist_path
            else (Path(config.pipeline.blacklist_path) if config.pipeline.blacklist_path else None)
        )
        self.qdrant_url = qdrant_url or config.qdrant.url
        self.qdrant_collection = qdrant_collection or config.qdrant.collection
        self.model_name = model_name or config.models.krissbert
        self.use_gliner = use_gliner if use_gliner is not None else config.pipeline.use_gliner
        self.use_dictionary = (
            use_dictionary if use_dictionary is not None else config.pipeline.use_dictionary
        )
        self.gliner_threshold = (
            gliner_threshold if gliner_threshold is not None else config.gliner.threshold
        )
        self.use_context = use_context if use_context is not None else config.pipeline.use_context

        # Components (lazy loaded)
        self._gliner_detector: GLiNERDetector | None = None
        self._dictionary_spotter: DictionarySpotter | None = None
        self._mention_cleanup: MentionCleanup | None = None
        self._concept_linker: ConceptLinkerService | None = None

    def load(self) -> None:
        """Load all pipeline components."""
        # Load GLiNER detector (skip if model doesn't exist)
        if self.use_gliner and self.gliner_model_path and self.gliner_model_path.exists():
            self._gliner_detector = GLiNERDetector(
                model_path=self.gliner_model_path,
                entity_types_path=self.entity_types_path,
                threshold=self.gliner_threshold,
            )
            self._gliner_detector.load()

        # Load dictionary spotter (skip if file doesn't exist)
        if self.use_dictionary and self.surface_forms_path and self.surface_forms_path.exists():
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

        # Load concept linker (KRISSBERT)
        self._concept_linker = ConceptLinkerService.load(
            model_name=self.model_name,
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
        top_k: int | None = None,
        use_context: bool | None = None,
    ) -> ExtractionResult:
        """
        Run the full extraction pipeline on a document.

        Args:
            text: Clinical text to process
            note_id: Optional document identifier
            top_k: Number of concept candidates to return (default from config)
            use_context: Whether to use context window (overrides instance setting)

        Returns:
            ExtractionResult with linked entities
        """
        start_time = time.perf_counter()

        config = get_config()
        top_k = top_k or config.search.top_k

        # Use instance setting if not overridden
        use_context = use_context if use_context is not None else self.use_context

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

        # Step 4: Link to concepts with context
        entities: list[LinkedEntity] = []

        if use_context:
            # Link each mention with document context
            for mention in cleaned_mentions:
                link_result = self._concept_linker.link_from_document(
                    text=text,
                    start=mention.start,
                    end=mention.end,
                    top_k=top_k,
                )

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
        else:
            # Link without context (batch mode, faster)
            mention_texts = [m.text for m in cleaned_mentions]
            linking_results = self._concept_linker.link_batch(mention_texts, top_k=top_k)

            for mention, link_result in zip(cleaned_mentions, linking_results, strict=True):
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
        top_k: int | None = None,
        use_context: bool | None = None,
    ) -> list[ExtractionResult]:
        """
        Run the full extraction pipeline on multiple documents.

        Args:
            texts: List of clinical texts
            note_ids: Optional list of document identifiers
            top_k: Number of concept candidates to return
            use_context: Whether to use context window

        Returns:
            List of ExtractionResult objects
        """
        if note_ids is None:
            note_ids = [None] * len(texts)

        results = []
        for text, note_id in zip(texts, note_ids, strict=True):
            result = self.extract(text, note_id=note_id, top_k=top_k, use_context=use_context)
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
        top_k: int | None = None,
        semantic_types: list[str] | None = None,
    ) -> list[list[ConceptMatch]]:
        """
        Run only concept linking on pre-detected mentions.

        Args:
            mentions: List of mention texts
            top_k: Number of candidates per mention (default from config)
            semantic_types: Optional list of semantic types to filter by

        Returns:
            List of candidate lists, one per mention
        """
        if not self._concept_linker or not self._concept_linker.is_loaded:
            raise RuntimeError("Concept linker not loaded. Call load() first.")

        if not mentions:
            return []

        results = self._concept_linker.link_batch(
            mentions, top_k=top_k, semantic_types=semantic_types
        )
        return [r.candidates for r in results]

    def link_mention_with_context(
        self,
        mention: str,
        left_context: str = "",
        right_context: str = "",
        top_k: int | None = None,
        semantic_types: list[str] | None = None,
    ) -> list[ConceptMatch]:
        """
        Link a single mention with surrounding context.

        Args:
            mention: Mention text to link
            left_context: Context before the mention
            right_context: Context after the mention
            top_k: Number of candidates to return (default from config)
            semantic_types: Optional list of semantic types to filter by

        Returns:
            List of ConceptMatch candidates
        """
        if not self._concept_linker or not self._concept_linker.is_loaded:
            raise RuntimeError("Concept linker not loaded. Call load() first.")

        result = self._concept_linker.link_with_context(
            mention=mention,
            left_context=left_context,
            right_context=right_context,
            top_k=top_k,
            semantic_types=semantic_types,
        )
        return result.candidates

    def link_from_document(
        self,
        text: str,
        start: int,
        end: int,
        top_k: int | None = None,
        semantic_types: list[str] | None = None,
    ) -> list[ConceptMatch]:
        """
        Link a mention using document context.

        Extracts context window from the document automatically.

        Args:
            text: Full document text
            start: Start offset of mention
            end: End offset of mention
            top_k: Number of candidates to return (default from config)
            semantic_types: Optional list of semantic types to filter by

        Returns:
            List of ConceptMatch candidates
        """
        if not self._concept_linker or not self._concept_linker.is_loaded:
            raise RuntimeError("Concept linker not loaded. Call load() first.")

        result = self._concept_linker.link_from_document(
            text=text,
            start=start,
            end=end,
            top_k=top_k,
            semantic_types=semantic_types,
        )
        return result.candidates
