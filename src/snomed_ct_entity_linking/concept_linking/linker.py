"""
Concept linking service - links mentions to SNOMED-CT concepts via embeddings and vector search.
"""

from dataclasses import dataclass, field

import torch
from qdrant_client import QdrantClient
from transformers import AutoModel, AutoTokenizer


@dataclass
class ConceptMatch:
    """A matched SNOMED-CT concept."""

    concept_id: str
    term: str
    score: float
    semantic_tag: str | None = None


@dataclass
class LinkingResult:
    """Result of linking a single mention."""

    mention: str
    candidates: list[ConceptMatch] = field(default_factory=list)


class ConceptLinkerService:
    """
    Service for linking mentions to SNOMED-CT concepts.

    Uses SapBERT embeddings and Qdrant vector search to find
    the most similar SNOMED-CT concepts for each mention.
    """

    def __init__(
        self,
        tokenizer=None,
        model=None,
        qdrant_client: QdrantClient | None = None,
        collection_name: str = "snomed_terms_sapbert",
        device: torch.device | None = None,
    ):
        """
        Initialize the service.

        Args:
            tokenizer: Pre-loaded tokenizer
            model: Pre-loaded embedding model
            qdrant_client: Pre-configured Qdrant client
            collection_name: Name of the Qdrant collection
            device: Device for model inference
        """
        self._tokenizer = tokenizer
        self._model = model
        self._qdrant_client = qdrant_client
        self._collection_name = collection_name
        self._device = device or torch.device("cpu")

    @classmethod
    def load(
        cls,
        sapbert_model: str = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext",
        qdrant_url: str = "http://localhost:6333",
        qdrant_api_key: str | None = None,
        collection_name: str = "snomed_terms_sapbert",
        device: str | None = None,
    ) -> "ConceptLinkerService":
        """
        Load the embedding model and connect to Qdrant.

        Args:
            sapbert_model: HuggingFace model ID for SapBERT
            qdrant_url: Qdrant server URL
            qdrant_api_key: Optional Qdrant API key
            collection_name: Name of the Qdrant collection
            device: Device to run on ('cuda', 'mps', 'cpu', or None for auto)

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

        # Connect to Qdrant
        qdrant_client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)

        return cls(
            tokenizer=tokenizer,
            model=model,
            qdrant_client=qdrant_client,
            collection_name=collection_name,
            device=device_obj,
        )

    def _embed_texts(
        self, texts: list[str], max_length: int = 64, batch_size: int = 32
    ) -> torch.Tensor:
        """
        Embed a list of texts using SapBERT.

        Args:
            texts: List of texts to embed
            max_length: Maximum token length
            batch_size: Batch size for inference

        Returns:
            Tensor of shape (len(texts), embedding_dim)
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

            all_embeddings.append(embeddings.cpu())

        return torch.cat(all_embeddings, dim=0)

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
        Link multiple mentions to SNOMED-CT concepts.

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

        # Embed all mentions
        embeddings = self._embed_texts(mentions)

        results = []
        for i, mention in enumerate(mentions):
            query_vector = embeddings[i].numpy().tolist()

            # Query Qdrant
            search_results = self._qdrant_client.search(
                collection_name=self._collection_name,
                query_vector=query_vector,
                limit=top_k,
            )

            # Build candidates
            candidates = []
            for hit in search_results:
                payload = hit.payload or {}
                candidates.append(
                    ConceptMatch(
                        concept_id=payload.get("concept_id", ""),
                        term=payload.get("term", ""),
                        score=float(hit.score),
                        semantic_tag=payload.get("semantic_tag"),
                    )
                )

            results.append(LinkingResult(mention=mention, candidates=candidates))

        return results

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
