"""
KRISSBERT embedding for concept linking.

Generates dense embeddings for medical terms using KRISSBERT with entity markers.
"""

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

# KRISSBERT model
DEFAULT_MODEL = "microsoft/BiomedNLP-KRISSBERT-PubMed-UMLS-EL"
DEFAULT_MAX_LENGTH = 128

# Entity markers
ENT_START = "<ENT>"
ENT_END = "</ENT>"


class KRISSBERTEmbedder:
    """
    KRISSBERT-based text embedder with entity markers.

    Generates 768-dimensional dense embeddings using the CLS token.
    Supports entity markers (<ENT> / </ENT>) for marking mentions.

    Args:
        model_name: HuggingFace model ID
        device: Device for inference ('cuda', 'mps', 'cpu', or None for auto)
        max_length: Maximum token length
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str | None = None,
        max_length: int = DEFAULT_MAX_LENGTH,
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length

        # Auto-select device
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"

        self.device = torch.device(device)
        self._tokenizer = None
        self._model = None

    def load(self) -> None:
        """Load the tokenizer and model, adding entity markers."""
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModel.from_pretrained(self.model_name)

        # Add entity markers as special tokens
        special_tokens = [ENT_START, ENT_END]
        existing_tokens = set(self._tokenizer.get_vocab().keys())
        tokens_to_add = [t for t in special_tokens if t not in existing_tokens]

        if tokens_to_add:
            self._tokenizer.add_special_tokens({"additional_special_tokens": tokens_to_add})
            self._model.resize_token_embeddings(len(self._tokenizer))

        self._model.to(self.device)
        self._model.eval()

    @property
    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._model is not None and self._tokenizer is not None

    @staticmethod
    def wrap_with_markers(text: str) -> str:
        """Wrap text with entity markers."""
        return f"{ENT_START} {text} {ENT_END}"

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
        parts = []
        if left_context:
            parts.append(left_context)
        parts.append(f"{ENT_START} {mention} {ENT_END}")
        if right_context:
            parts.append(right_context)
        return " ".join(parts)

    @torch.inference_mode()
    def embed(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """
        Embed a list of texts.

        Args:
            texts: List of texts to embed (should already have entity markers)
            batch_size: Batch size for inference

        Returns:
            numpy array of shape (len(texts), 768), L2-normalized
        """
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Call load() first.")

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
