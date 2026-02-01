"""
GLiNER-based mention detection.

Wraps a fine-tuned GLiNER model for detecting medical entities in clinical text.
Handles chunking for long documents.
"""

from pathlib import Path

from snomed_ct_entity_linking.mention_detection.types import DetectedMention

# Chunking configuration
DEFAULT_MAX_CHARS = 8000
DEFAULT_OVERLAP = 800
DEFAULT_THRESHOLD = 0.5


class GLiNERDetector:
    """
    GLiNER-based mention detector.

    Args:
        model_path: Path to fine-tuned GLiNER model directory
        entity_types_path: Path to entity_types.json
        threshold: Confidence threshold for predictions
        max_chars: Maximum characters per chunk
        overlap: Overlap between chunks
    """

    def __init__(
        self,
        model_path: str | Path,
        entity_types_path: str | Path,
        threshold: float = DEFAULT_THRESHOLD,
        max_chars: int = DEFAULT_MAX_CHARS,
        overlap: int = DEFAULT_OVERLAP,
    ) -> None:
        self.model_path = Path(model_path)
        self.entity_types_path = Path(entity_types_path)
        self.threshold = threshold
        self.max_chars = max_chars
        self.overlap = overlap

        self._model = None
        self._entity_types: list[str] = []

    def load(self) -> None:
        """Load the GLiNER model and entity types."""
        raise NotImplementedError("TODO: Implement GLiNER loading")

    def detect(self, text: str) -> list[DetectedMention]:
        """
        Detect mentions in text.

        Handles chunking internally for long documents.

        Args:
            text: Clinical text to process

        Returns:
            List of detected mentions with character offsets
        """
        raise NotImplementedError("TODO: Implement GLiNER detection")

    def _chunk_text(self, text: str) -> list[tuple[int, int, str]]:
        """
        Split text into overlapping chunks.

        Returns:
            List of (start_offset, end_offset, chunk_text)
        """
        raise NotImplementedError("TODO: Implement text chunking")

    def _prune_overlapping_spans(
        self, mentions: list[DetectedMention]
    ) -> list[DetectedMention]:
        """
        Remove overlapping spans, keeping higher score + longer span.

        Args:
            mentions: List of potentially overlapping mentions

        Returns:
            Non-overlapping mentions
        """
        raise NotImplementedError("TODO: Implement overlap pruning")
