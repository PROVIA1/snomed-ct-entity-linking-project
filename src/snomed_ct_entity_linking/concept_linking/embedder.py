"""
SapBERT embedding for concept linking.

Generates dense embeddings for medical terms using SapBERT.
"""

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

DEFAULT_MODEL = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"
DEFAULT_MAX_LENGTH = 64


class SapBERTEmbedder:
    """
    SapBERT-based text embedder.

    Generates 768-dimensional dense embeddings using the CLS token.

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
        """Load the tokenizer and model."""
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModel.from_pretrained(self.model_name)
        self._model.to(self.device)
        self._model.eval()

    @property
    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._model is not None and self._tokenizer is not None

    @torch.inference_mode()
    def embed(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """
        Embed a list of texts.

        Args:
            texts: List of texts to embed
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
            text: Text to embed

        Returns:
            numpy array of shape (768,), L2-normalized
        """
        return self.embed([text])[0]
