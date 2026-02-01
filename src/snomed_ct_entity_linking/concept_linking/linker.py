"""
Concept linking service - links mentions to SNOMED-CT concepts via embeddings and vector search.

Uses hybrid search combining:
- Dense: SapBERT embeddings (768 dim)
- Sparse: BM25 with character 3-grams

Fusion via Reciprocal Rank Fusion (RRF).
See PRODUCTION_IMPLEMENTATION_REPORT.md for details.
"""

from pathlib import Path

import numpy as np
import torch
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Fusion,
    FusionQuery,
    NamedSparseVector,
    NamedVector,
    Prefetch,
    SparseVector,
)
from transformers import AutoModel, AutoTokenizer

from snomed_ct_entity_linking.concept_linking.sparse_encoder import BM25SparseEncoder
from snomed_ct_entity_linking.concept_linking.types import ConceptMatch, LinkingResult

# Default search parameters
DEFAULT_DENSE_LIMIT = 50
DEFAULT_SPARSE_LIMIT = 50
DEFAULT_FUSION_LIMIT = 10

# Vector names in hybrid collection
DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"


class ConceptLinkerService:
    """
    Service for linking mentions to SNOMED-CT concepts.

    Uses hybrid search combining:
    - Dense: SapBERT embeddings via prefetch
    - Sparse: BM25 character 3-grams via prefetch
    - Fusion: Reciprocal Rank Fusion (RRF)
    """

    def __init__(
        self,
        tokenizer=None,
        model=None,
        qdrant_client: QdrantClient | None = None,
        collection_name: str = "snomed_terms_sapbert_hybrid",
        device: torch.device | None = None,
        bm25_encoder: BM25SparseEncoder | None = None,
        dense_limit: int = DEFAULT_DENSE_LIMIT,
        sparse_limit: int = DEFAULT_SPARSE_LIMIT,
    ):
        """
        Initialize the service.

        Args:
            tokenizer: Pre-loaded tokenizer
            model: Pre-loaded embedding model
            qdrant_client: Pre-configured Qdrant client
            collection_name: Name of the Qdrant collection
            device: Device for model inference
            bm25_encoder: Pre-loaded BM25 sparse encoder
            dense_limit: Number of candidates from dense search
            sparse_limit: Number of candidates from sparse search
        """
        self._tokenizer = tokenizer
        self._model = model
        self._qdrant_client = qdrant_client
        self._collection_name = collection_name
        self._device = device or torch.device("cpu")
        self._bm25_encoder = bm25_encoder
        self._dense_limit = dense_limit
        self._sparse_limit = sparse_limit

    @classmethod
    def load(
        cls,
        sapbert_model: str = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext",
        bm25_encoder_path: str | Path | None = None,
        qdrant_url: str = "http://localhost:6333",
        qdrant_api_key: str | None = None,
        collection_name: str = "snomed_terms_sapbert_hybrid",
        device: str | None = None,
        dense_limit: int = DEFAULT_DENSE_LIMIT,
        sparse_limit: int = DEFAULT_SPARSE_LIMIT,
    ) -> "ConceptLinkerService":
        """
        Load the embedding model, BM25 encoder, and connect to Qdrant.

        Args:
            sapbert_model: HuggingFace model ID for SapBERT
            bm25_encoder_path: Path to BM25 encoder pickle
            qdrant_url: Qdrant server URL
            qdrant_api_key: Optional Qdrant API key
            collection_name: Name of the Qdrant collection
            device: Device to run on ('cuda', 'mps', 'cpu', or None for auto)
            dense_limit: Number of candidates from dense search
            sparse_limit: Number of candidates from sparse search

        Returns:
            Initialized ConceptLinkerService
        """
        # Auto-select device
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        device_obj = torch.device(device)

        # Load tokenizer and model
        tokenizer = AutoTokenizer.from_pretrained(sapbert_model)
        model = AutoModel.from_pretrained(sapbert_model)
        model.to(device_obj)
        model.eval()

        # Load BM25 encoder if path provided
        bm25_encoder = None
        if bm25_encoder_path:
            bm25_encoder = BM25SparseEncoder.load(bm25_encoder_path)

        # Connect to Qdrant
        qdrant_client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)

        return cls(
            tokenizer=tokenizer,
            model=model,
            qdrant_client=qdrant_client,
            collection_name=collection_name,
            device=device_obj,
            bm25_encoder=bm25_encoder,
            dense_limit=dense_limit,
            sparse_limit=sparse_limit,
        )

    def _embed_texts(
        self, texts: list[str], max_length: int = 64, batch_size: int = 32
    ) -> np.ndarray:
        """
        Embed a list of texts using SapBERT.

        Args:
            texts: List of texts to embed
            max_length: Maximum token length
            batch_size: Batch size for inference

        Returns:
            numpy array of shape (len(texts), embedding_dim)
        """
        if self._model is None or self._tokenizer is None:
            raise RuntimeError("Model not loaded. Call load() first.")

        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]

            # Tokenize
            inputs = self._tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            inputs = {k: v.to(self._device) for k, v in inputs.items()}

            # Get embeddings
            with torch.no_grad():
                outputs = self._model(**inputs)
                # Use CLS token embedding
                embeddings = outputs.last_hidden_state[:, 0, :]

            all_embeddings.append(embeddings.cpu().numpy())

        return np.concatenate(all_embeddings, axis=0)

    def _encode_sparse(self, text: str) -> tuple[list[int], list[float]]:
        """
        Encode text to sparse vector using BM25.

        Args:
            text: Text to encode

        Returns:
            (indices, values) for sparse vector
        """
        if self._bm25_encoder is None:
            raise RuntimeError("BM25 encoder not loaded.")
        return self._bm25_encoder.encode(text)

    def link(self, mention: str, top_k: int = 5) -> LinkingResult:
        """
        Link a single mention to SNOMED-CT concepts.

        Args:
            mention: Mention text to link
            top_k: Number of candidates to return

        Returns:
            LinkingResult with ranked candidates

        Note:
            This is a blocking call (embedding + Qdrant query).
            Use run_in_executor when calling from async context.
        """
        results = self.link_batch([mention], top_k=top_k)
        return results[0] if results else LinkingResult(mention=mention, candidates=[])

    def link_batch(self, mentions: list[str], top_k: int = 5) -> list[LinkingResult]:
        """
        Link multiple mentions to SNOMED-CT concepts using hybrid search.

        Args:
            mentions: List of mention texts to link
            top_k: Number of candidates to return per mention

        Returns:
            List of LinkingResult objects with candidates
        """
        if not mentions:
            return []

        if self._qdrant_client is None:
            raise RuntimeError("Qdrant client not initialized. Call load() first.")

        # Check if we can do hybrid search
        use_hybrid = self._bm25_encoder is not None

        # Embed all mentions (dense)
        embeddings = self._embed_texts(mentions)

        results = []
        for i, mention in enumerate(mentions):
            dense_vector = embeddings[i].tolist()

            if use_hybrid:
                # Hybrid search with RRF fusion
                candidates = self._hybrid_search(mention, dense_vector, top_k)
            else:
                # Dense-only fallback
                candidates = self._dense_search(dense_vector, top_k)

            results.append(LinkingResult(mention=mention, candidates=candidates))

        return results

    def _hybrid_search(
        self, mention: str, dense_vector: list[float], top_k: int
    ) -> list[ConceptMatch]:
        """
        Perform hybrid search with RRF fusion.

        Args:
            mention: Mention text (for sparse encoding)
            dense_vector: Dense embedding
            top_k: Number of results

        Returns:
            List of ConceptMatch candidates
        """
        # Encode sparse vector
        sparse_indices, sparse_values = self._encode_sparse(mention)

        # Build prefetch queries
        prefetch = [
            Prefetch(
                query=NamedVector(name=DENSE_VECTOR_NAME, vector=dense_vector),
                limit=self._dense_limit,
            ),
            Prefetch(
                query=NamedSparseVector(
                    name=SPARSE_VECTOR_NAME,
                    vector=SparseVector(indices=sparse_indices, values=sparse_values),
                ),
                limit=self._sparse_limit,
            ),
        ]

        # Query with RRF fusion
        search_results = self._qdrant_client.query_points(
            collection_name=self._collection_name,
            prefetch=prefetch,
            query=FusionQuery(fusion=Fusion.RRF),
            limit=top_k,
        )

        return self._build_candidates(search_results.points)

    def _dense_search(self, dense_vector: list[float], top_k: int) -> list[ConceptMatch]:
        """
        Perform dense-only search.

        Args:
            dense_vector: Dense embedding
            top_k: Number of results

        Returns:
            List of ConceptMatch candidates
        """
        search_results = self._qdrant_client.search(
            collection_name=self._collection_name,
            query_vector=NamedVector(name=DENSE_VECTOR_NAME, vector=dense_vector),
            limit=top_k,
        )

        return self._build_candidates(search_results)

    def _build_candidates(self, hits) -> list[ConceptMatch]:
        """Build ConceptMatch list from search results."""
        candidates = []
        for hit in hits:
            payload = hit.payload or {}
            candidates.append(
                ConceptMatch(
                    concept_id=payload.get("concept_id", ""),
                    term=payload.get("term", ""),
                    score=float(hit.score) if hit.score else 0.0,
                    semantic_tag=payload.get("semantic_tag"),
                )
            )
        return candidates

    async def check_connection(self) -> bool:
        """Check if Qdrant is reachable."""
        if self._qdrant_client is None:
            return False
        try:
            # Try to get collection info
            self._qdrant_client.get_collection(self._collection_name)
            return True
        except Exception:
            return False

    @property
    def is_loaded(self) -> bool:
        """Check if the service is ready."""
        return self._model is not None and self._qdrant_client is not None

    @property
    def has_sparse_encoder(self) -> bool:
        """Check if sparse encoder is available for hybrid search."""
        return self._bm25_encoder is not None
