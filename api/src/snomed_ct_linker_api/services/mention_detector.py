"""
Mention detection service - wraps NER models for inference.
"""

from dataclasses import dataclass


@dataclass
class DetectedMention:
    """A detected mention from NER."""

    start: int
    end: int
    text: str
    confidence: float | None = None


class MentionDetectorService:
    """
    Service for detecting medical entity mentions in clinical text.

    Wraps the trained NER models (Bio_ClinicalBERT, GLiNER, etc.)
    and provides a clean interface for inference.
    """

    def __init__(self):
        """Initialize the service (models loaded separately via load())."""
        self._model = None
        self._tokenizer = None
        self._config = None

    @classmethod
    def load(
        cls,
        model_path: str | None = None,
        config_path: str | None = None,
        device: str | None = None,
    ) -> "MentionDetectorService":
        """
        Load the NER model and return a ready-to-use service.

        Args:
            model_path: Path to the trained model checkpoint
            config_path: Path to the model config JSON
            device: Device to run on ('cuda', 'cpu', or None for auto)

        Returns:
            Initialized MentionDetectorService
        """
        # TODO: Implement model loading
        # This should adapt code from:
        # research/scripts/mention_detection/clinical_ner/inference_clinical_ner.py

        service = cls()
        # service._model = ...
        # service._tokenizer = ...
        # service._config = ...
        return service

    def predict(self, text: str) -> list[DetectedMention]:
        """
        Detect medical mentions in the given text.

        Args:
            text: Clinical text to process

        Returns:
            List of detected mentions with character offsets

        Note: This is a blocking call (runs model inference).
              Use run_in_executor when calling from async context.
        """
        # TODO: Implement prediction
        # This should adapt the predict_note() method from:
        # research/scripts/mention_detection/clinical_ner/inference_clinical_ner.py

        if self._model is None:
            raise RuntimeError("Model not loaded. Call load() first.")

        mentions: list[DetectedMention] = []
        return mentions

    def predict_batch(self, texts: list[str]) -> list[list[DetectedMention]]:
        """
        Detect medical mentions in multiple texts.

        Args:
            texts: List of clinical texts to process

        Returns:
            List of mention lists, one per input text

        Note: Batches tokenization and model inference for efficiency.
        """
        # TODO: Implement batch prediction
        # Adapt from: research/scripts/mention_detection/clinical_ner/inference_clinical_ner.py
        raise NotImplementedError("Batch prediction not yet implemented")

    @property
    def is_loaded(self) -> bool:
        """Check if the model is loaded."""
        return self._model is not None
