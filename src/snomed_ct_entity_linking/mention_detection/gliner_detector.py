"""
GLiNER-based mention detection.

Wraps a fine-tuned GLiNER model for detecting medical entities in clinical text.
Handles chunking for long documents.
"""

import json
from pathlib import Path

from snomed_ct_entity_linking.config import get_config
from snomed_ct_entity_linking.mention_detection.types import DetectedMention

# Punctuation to trim from spans
TRAIL_PUNCT = set(".,;:!?)]}>\"'")
LEAD_PUNCT = set("([<{\"'")


def _snap_span(text: str, start: int, end: int) -> tuple[int, int, str]:
    """
    Align offsets with the actual surface form.

    Trims leading/trailing whitespace and punctuation.

    Returns:
        (new_start, new_end, mention_text)
    """
    if start >= end:
        return start, end, ""

    # Trim leading whitespace
    while start < end and text[start].isspace():
        start += 1
    # Trim trailing whitespace
    while end > start and text[end - 1].isspace():
        end -= 1

    # Trim leading punctuation
    while start < end and text[start] in LEAD_PUNCT:
        start += 1
        while start < end and text[start].isspace():
            start += 1

    # Trim trailing punctuation
    while end > start and text[end - 1] in TRAIL_PUNCT:
        end -= 1
        while end > start and text[end - 1].isspace():
            end -= 1

    return start, end, text[start:end]


class GLiNERDetector:
    """
    GLiNER-based mention detector.

    All parameters default to values from config.yaml.

    Args:
        model_path: Path to fine-tuned GLiNER model directory
        entity_types_path: Path to entity_types.json
        threshold: Confidence threshold for predictions
        max_chars: Maximum characters per chunk
        overlap: Overlap between chunks
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        entity_types_path: str | Path | None = None,
        threshold: float | None = None,
        max_chars: int | None = None,
        overlap: int | None = None,
    ) -> None:
        config = get_config()

        # Apply config defaults
        if model_path:
            self.model_path = Path(model_path)
        elif config.models.gliner_path:
            self.model_path = Path(config.models.gliner_path)
        else:
            self.model_path = None

        if entity_types_path:
            self.entity_types_path = Path(entity_types_path)
        elif config.models.entity_types_path:
            self.entity_types_path = Path(config.models.entity_types_path)
        elif self.model_path:
            self.entity_types_path = self.model_path / "entity_types.json"
        else:
            self.entity_types_path = None

        self.threshold = threshold if threshold is not None else config.gliner.threshold
        self.max_chars = max_chars if max_chars is not None else config.gliner.max_chars
        self.overlap = overlap if overlap is not None else config.gliner.overlap

        self._model = None
        self._entity_types: list[str] = []

    def load(self) -> None:
        """Load the GLiNER model and entity types."""
        if self.model_path is None:
            raise ValueError("No model path configured. Set models.gliner_path in config.yaml")

        try:
            from gliner import GLiNER
        except ImportError as e:
            raise ImportError("GLiNER is required. Install with: pip install gliner") from e

        # Load model
        self._model = GLiNER.from_pretrained(str(self.model_path))
        self._model.eval()

        # Load entity types
        if self.entity_types_path and self.entity_types_path.exists():
            with open(self.entity_types_path, encoding="utf-8") as f:
                self._entity_types = json.load(f)
        else:
            raise FileNotFoundError(f"Entity types file not found: {self.entity_types_path}")

    @property
    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._model is not None

    def detect(self, text: str) -> list[DetectedMention]:
        """
        Detect mentions in text.

        Handles chunking internally for long documents.

        Args:
            text: Clinical text to process

        Returns:
            List of detected mentions with character offsets
        """
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Call load() first.")

        if not text or not text.strip():
            return []

        all_mentions: list[DetectedMention] = []

        # Process text in chunks
        for chunk_start, _chunk_end, chunk_text in self._chunk_text(text):
            predictions = self._model.predict_entities(
                chunk_text,
                labels=self._entity_types,
                threshold=self.threshold,
            )

            for pred in predictions:
                # Adjust offsets to document level
                start = int(pred["start"]) + chunk_start
                end = int(pred["end"]) + chunk_start

                # Snap span boundaries
                start, end, mention_text = _snap_span(text, start, end)

                if start < end and mention_text:
                    all_mentions.append(
                        DetectedMention(
                            start=start,
                            end=end,
                            text=mention_text,
                            score=float(pred.get("score", 0.0)),
                            source="gliner",
                        )
                    )

        # Prune overlapping spans
        return self._prune_overlapping_spans(all_mentions)

    def _chunk_text(self, text: str) -> list[tuple[int, int, str]]:
        """
        Split text into overlapping chunks.

        Returns:
            List of (start_offset, end_offset, chunk_text)
        """
        n = len(text)
        chunks = []
        step = self.max_chars - self.overlap
        start = 0

        while start < n:
            end = min(start + self.max_chars, n)
            chunks.append((start, end, text[start:end]))
            if end == n:
                break
            start += step

        return chunks

    def _prune_overlapping_spans(self, mentions: list[DetectedMention]) -> list[DetectedMention]:
        """
        Remove overlapping spans, keeping higher score + longer span.

        Args:
            mentions: List of potentially overlapping mentions

        Returns:
            Non-overlapping mentions
        """
        if not mentions:
            return []

        # Sort by: higher score, longer span, earlier start
        def sort_key(m: DetectedMention) -> tuple:
            return (-(m.score or 0.0), -(m.end - m.start), m.start)

        sorted_mentions = sorted(mentions, key=sort_key)

        kept: list[DetectedMention] = []
        occupied: set[int] = set()

        for mention in sorted_mentions:
            # Check if any character in this span is already occupied
            span_chars = set(range(mention.start, mention.end))
            if span_chars & occupied:
                continue  # Overlaps with a kept span

            kept.append(mention)
            occupied.update(span_chars)

        # Sort by position for output
        return sorted(kept, key=lambda m: (m.start, m.end))
