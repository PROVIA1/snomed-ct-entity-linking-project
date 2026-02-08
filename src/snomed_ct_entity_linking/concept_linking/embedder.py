"""
KRISSBERT embedding for concept linking.

Generates dense embeddings for medical terms using KRISSBERT with entity markers.
"""

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from snomed_ct_entity_linking.concept_linking.utils import (
    ENT_START,
    ENT_END,
    add_entity_markers_to_tokenizer,
    build_query,
    get_device,
    wrap_with_markers,
)
from snomed_ct_entity_linking.config import get_config


class KRISSBERTEmbedder:
    """
    KRISSBERT-based text embedder with entity markers.

    Generates 768-dimensional dense embeddings using the CLS token.
    Supports entity markers (<ENT> / </ENT>) for marking mentions.

    Args:
        model_name: HuggingFace model ID (default from config)
        device: Device for inference ('cuda', 'mps', 'cpu', or None for auto)
        max_length: Maximum token length (default from config)
    """

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        max_length: int | None = None,
    ) -> None:
        config = get_config()

        self.model_name = model_name or config.models.krissbert
        self.max_length = max_length or config.search.max_length
        self.device = get_device(device)
        self._tokenizer = None
        self._model = None

    def load(self) -> None:
        """Load the tokenizer and model, adding entity markers."""
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModel.from_pretrained(self.model_name)

        # Add entity markers as special tokens
        add_entity_markers_to_tokenizer(self._tokenizer, self._model)

        self._model.to(self.device)
        self._model.eval()

    @property
    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._model is not None and self._tokenizer is not None

    @staticmethod
    def wrap_with_markers(text: str) -> str:
        """Wrap text with entity markers."""
        return wrap_with_markers(text)

    @staticmethod
    def build_query(
        mention: str,
        left_context: str = "",
        right_context: str = "",
    ) -> str:
        """
        Build KRISSBERT-style query with entity markers and context.

        Args:
            mention: The mention text to wrap with markers
            left_context: Context before the mention
            right_context: Context after the mention

        Returns:
            Formatted query string with entity markers
        """
        return build_query(mention, left_context, right_context)

    @torch.inference_mode()
    def embed(self, texts: list[str], batch_size: int | None = None) -> np.ndarray:
        """
        Embed a list of texts.

        Args:
            texts: List of texts to embed (should already have entity markers)
            batch_size: Batch size for inference (default from config)

        Returns:
            numpy array of shape (len(texts), 768), L2-normalized
        """
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Call load() first.")

        if batch_size is None:
            batch_size = get_config().processing.batch_size

        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]

            inputs = self._tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)

            outputs = self._model(**inputs)
            # CLS token embedding
            cls_embeddings = outputs.last_hidden_state[:, 0, :]
            # L2 normalize
            normalized = F.normalize(cls_embeddings, p=2, dim=1)

            all_embeddings.append(normalized.cpu().numpy())

        return np.concatenate(all_embeddings, axis=0).astype(np.float32)

    def embed_single(self, text: str) -> np.ndarray:
        """
        Embed a single text.

        Args:
            text: Text to embed (should already have entity markers)

        Returns:
            numpy array of shape (768,), L2-normalized
        """
        return self.embed([text])[0]

    def embed_mention(
        self,
        mention: str,
        left_context: str = "",
        right_context: str = "",
    ) -> np.ndarray:
        """
        Embed a mention with optional context.

        Convenience method that wraps the mention with entity markers
        and optional context, then embeds.

        Args:
            mention: The mention text
            left_context: Context before the mention
            right_context: Context after the mention

        Returns:
            numpy array of shape (768,), L2-normalized
        """
        query = self.build_query(mention, left_context, right_context)
        return self.embed_single(query)
