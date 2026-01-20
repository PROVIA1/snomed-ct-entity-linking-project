"""
Concept linking service - links mentions to SNOMED-CT concepts via Qdrant.
"""

from dataclasses import dataclass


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
    candidates: list[ConceptMatch]


class ConceptLinkerService:
    """
    Service for linking mentions to SNOMED-CT concepts.

    Uses SapBERT embeddings and Qdrant vector search to find
    the most similar SNOMED-CT concepts for each mention.
    """

    def __init__(self):
        """Initialize the service (connections established via load())."""
        self._tokenizer = None
        self._model = None
        self._qdrant_client = None
        self._collection_name: str | None = None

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
            device: Device to run on ('cuda', 'cpu', or None for auto)

        Returns:
            Initialized ConceptLinkerService
        """
        # TODO: Implement loading
        # This should adapt code from:
        # research/scripts/full_pipeline/link_preds_qdrant.py

        service = cls()
        service._collection_name = collection_name
        # service._tokenizer = AutoTokenizer.from_pretrained(sapbert_model)
        # service._model = AutoModel.from_pretrained(sapbert_model).to(device).eval()
        # service._qdrant_client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
        return service

    def link(self, mention: str, top_k: int = 5) -> LinkingResult:
        """
        Link a single mention to SNOMED-CT concepts.

        Args:
            mention: Mention text to link
            top_k: Number of candidates to return

        Returns:
            LinkingResult with ranked candidates

        Note: This is a blocking call (embedding + Qdrant query).
              Use run_in_executor when calling from async context.
        """
        # TODO: Implement linking
        # Adapt from: research/scripts/full_pipeline/link_preds_qdrant.py
        raise NotImplementedError("Linking not yet implemented")

    def link_batch(self, mentions: list[str], top_k: int = 5) -> list[LinkingResult]:
        """
        Link multiple mentions to SNOMED-CT concepts.

        Args:
            mentions: List of mention texts to link
            top_k: Number of candidates to return per mention

        Returns:
            List of LinkingResult objects with candidates

        Note: Batches embedding and Qdrant queries for efficiency.
        """
        # TODO: Implement batch linking
        # Adapt from: research/scripts/full_pipeline/link_preds_qdrant.py
        raise NotImplementedError("Batch linking not yet implemented")

    async def link_batch_async(self, mentions: list[str], top_k: int = 5) -> list[LinkingResult]:
        """
        Link multiple mentions to SNOMED-CT concepts (async version).

        Args:
            mentions: List of mention texts to link
            top_k: Number of candidates to return per mention

        Returns:
            List of LinkingResult objects with candidates
        """
        # TODO: Implement async batch linking
        # Run embedding in executor, use async Qdrant client
        raise NotImplementedError("Async batch linking not yet implemented")

    @property
    def is_loaded(self) -> bool:
        """Check if the service is ready."""
        return self._model is not None and self._qdrant_client is not None

    async def check_connection(self) -> bool:
        """Check if Qdrant is reachable."""
        if self._qdrant_client is None:
            return False
        try:
            # TODO: Implement connection check
            return True
        except Exception:
            return False
