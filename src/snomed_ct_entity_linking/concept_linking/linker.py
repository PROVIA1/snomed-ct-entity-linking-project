"""
Concept linking service - links mentions to SNOMED-CT concepts via KRISSBERT embeddings.

Uses dense vector search with:
- KRISSBERT embeddings with entity markers (<ENT> / </ENT>)
- Optional context window for disambiguation
- Optional semantic type filtering
- Deduplication by concept_id (returns best score per concept)
"""

import numpy as np
import torch
import torch.nn.functional as F
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchAny
from transformers import AutoModel, AutoTokenizer

from snomed_ct_entity_linking.concept_linking.types import ConceptMatch, LinkingResult

# Entity markers
ENT_START = "<ENT>"
ENT_END = "</ENT>"

# KRISSBERT model
DEFAULT_MODEL = "microsoft/BiomedNLP-KRISSBERT-PubMed-UMLS-EL"

# Search parameters
DEFAULT_CONTEXT_WINDOW = 10  # words on each side
DEFAULT_FETCH_LIMIT = 5000  # fetch many candidates, then dedupe
DEFAULT_TOP_K = 5

# Type mapping for semantic filtering
TYPE_TO_PARENT = {
    "procedure": "procedure",
    "regime/therapy": "procedure",
    "Procedure": "procedure",
    "Regime/therapy": "procedure",
    "body structure": "body structure",
    "morphologic abnormality": "body structure",
    "cell structure": "body structure",
    "Body structure": "body structure",
    "Morphologic abnormality": "body structure",
    "Cell structure": "body structure",
    "finding": "finding",
    "disorder": "finding",
    "clinical finding": "finding",
    "Finding": "finding",
    "Disorder": "finding",
    "Clinical finding": "finding",
}

VALID_PARENT_TYPES = {"procedure", "body structure", "finding"}


def get_parent_type(type_str: str | None) -> str | None:
    """Map a semantic type string to its parent category."""
    if type_str is None:
        return None
    if isinstance(type_str, float):
        return None
    type_str = str(type_str).strip()
    if not type_str or type_str.lower() in {"nan", "none", "null", ""}:
        return None

    # Direct lookup
    parent = TYPE_TO_PARENT.get(type_str)
    if parent:
        return parent

    # Case-insensitive lookup
    parent = TYPE_TO_PARENT.get(type_str.lower())
    if parent:
        return parent

    # Partial match
    type_lower = type_str.lower()
    for key, value in TYPE_TO_PARENT.items():
        if key.lower() in type_lower or type_lower in key.lower():
            return value

    return None


def get_filter_types_for_parent(parent_type: str) -> list[str] | None:
    """Get the list of semantic_tag values to filter on for a parent type."""
    if parent_type == "procedure":
        return ["procedure", "regime/therapy"]
    elif parent_type == "body structure":
        return ["body structure", "morphologic abnormality", "cell structure"]
    elif parent_type == "finding":
        return ["finding", "disorder"]
    return None


def extract_context_window(
    text: str,
    start: int,
    end: int,
    window_words: int = 10,
) -> tuple[str, str, str]:
    """
    Extract context window around a mention.

    Args:
        text: Full document text
        start: Start offset of mention
        end: End offset of mention
        window_words: Number of words on each side

    Returns:
        (left_context, mention, right_context)
    """
    if not text or start < 0 or end > len(text):
        return "", "", ""

    mention = text[start:end]

    left_text = text[:start]
    left_words = left_text.split()
    left_context = " ".join(left_words[-window_words:]) if left_words else ""

    right_text = text[end:]
    right_words = right_text.split()
    right_context = " ".join(right_words[:window_words]) if right_words else ""

    return left_context, mention, right_context


class ConceptLinkerService:
    """
    Service for linking mentions to SNOMED-CT concepts using KRISSBERT.

    Uses dense vector search with:
    - Entity markers (<ENT> / </ENT>)
    - Optional context window for disambiguation
    - Deduplication by concept_id
    """

    def __init__(
        self,
        tokenizer=None,
        model=None,
        qdrant_client: QdrantClient | None = None,
        collection_name: str = "snomed_krissbert",
        device: torch.device | None = None,
        context_window: int = DEFAULT_CONTEXT_WINDOW,
        fetch_limit: int = DEFAULT_FETCH_LIMIT,
    ):
        """
        Initialize the service.

        Args:
            tokenizer: Pre-loaded tokenizer
            model: Pre-loaded embedding model
            qdrant_client: Pre-configured Qdrant client
            collection_name: Name of the Qdrant collection
            device: Device for model inference
            context_window: Number of words on each side for context
            fetch_limit: Number of candidates to fetch before deduplication
        """
        self._tokenizer = tokenizer
        self._model = model
        self._qdrant_client = qdrant_client
        self._collection_name = collection_name
        self._device = device or torch.device("cpu")
        self._context_window = context_window
        self._fetch_limit = fetch_limit

    @classmethod
    def load(
        cls,
        model_name: str = DEFAULT_MODEL,
        qdrant_url: str = "http://localhost:6333",
        qdrant_api_key: str | None = None,
        collection_name: str = "snomed_krissbert",
        device: str | None = None,
        context_window: int = DEFAULT_CONTEXT_WINDOW,
        fetch_limit: int = DEFAULT_FETCH_LIMIT,
    ) -> "ConceptLinkerService":
        """
        Load the KRISSBERT model and connect to Qdrant.

        Args:
            model_name: HuggingFace model ID for KRISSBERT
            qdrant_url: Qdrant server URL
            qdrant_api_key: Optional Qdrant API key
            collection_name: Name of the Qdrant collection
            device: Device to run on ('cuda', 'mps', 'cpu', or None for auto)
            context_window: Number of words on each side for context
            fetch_limit: Number of candidates to fetch before deduplication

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
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name)

        # Add entity markers as special tokens
        special_tokens = [ENT_START, ENT_END]
        existing_tokens = set(tokenizer.get_vocab().keys())
        tokens_to_add = [t for t in special_tokens if t not in existing_tokens]

        if tokens_to_add:
            tokenizer.add_special_tokens({"additional_special_tokens": tokens_to_add})
            model.resize_token_embeddings(len(tokenizer))

        model.to(device_obj)
        model.eval()

        # Connect to Qdrant
        qdrant_client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key, timeout=180)

        return cls(
            tokenizer=tokenizer,
            model=model,
            qdrant_client=qdrant_client,
            collection_name=collection_name,
            device=device_obj,
            context_window=context_window,
            fetch_limit=fetch_limit,
        )

    def _build_query(
        self,
        mention: str,
        left_context: str = "",
        right_context: str = "",
    ) -> str:
        """Build KRISSBERT-style query with entity markers."""
        parts = []
        if left_context:
            parts.append(left_context)
        parts.append(f"{ENT_START} {mention} {ENT_END}")
        if right_context:
            parts.append(right_context)
        return " ".join(parts)

    @torch.inference_mode()
    def _embed_texts(
        self, texts: list[str], max_length: int = 128, batch_size: int = 32
    ) -> np.ndarray:
        """
        Embed a list of texts using KRISSBERT.

        Args:
            texts: List of texts to embed (should have entity markers)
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

            inputs = self._tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            inputs = {k: v.to(self._device) for k, v in inputs.items()}

            outputs = self._model(**inputs)
            # Use CLS token embedding
            embeddings = outputs.last_hidden_state[:, 0, :]
            # L2 normalize
            embeddings = F.normalize(embeddings, p=2, dim=1)

            all_embeddings.append(embeddings.cpu().numpy())

        return np.concatenate(all_embeddings, axis=0).astype(np.float32)

    def link(
        self,
        mention: str,
        top_k: int = DEFAULT_TOP_K,
        semantic_types: list[str] | None = None,
    ) -> LinkingResult:
        """
        Link a single mention to SNOMED-CT concepts.

        Args:
            mention: Mention text to link
            top_k: Number of candidates to return
            semantic_types: Optional list of semantic types to filter by

        Returns:
            LinkingResult with ranked candidates

        Note:
            This wraps the mention with entity markers.
            For context-aware linking, use link_with_context().
        """
        results = self.link_batch([mention], top_k=top_k, semantic_types=semantic_types)
        return results[0] if results else LinkingResult(mention=mention, candidates=[])

    def link_with_context(
        self,
        mention: str,
        left_context: str = "",
        right_context: str = "",
        top_k: int = DEFAULT_TOP_K,
        semantic_types: list[str] | None = None,
    ) -> LinkingResult:
        """
        Link a mention with surrounding context.

        Args:
            mention: Mention text to link
            left_context: Context before the mention
            right_context: Context after the mention
            top_k: Number of candidates to return
            semantic_types: Optional list of semantic types to filter by

        Returns:
            LinkingResult with ranked candidates
        """
        query = self._build_query(mention, left_context, right_context)
        embedding = self._embed_texts([query])[0]

        candidates = self._search_and_dedupe(
            query_vector=embedding,
            top_k=top_k,
            semantic_types=semantic_types,
        )

        return LinkingResult(mention=mention, candidates=candidates)

    def link_from_document(
        self,
        text: str,
        start: int,
        end: int,
        top_k: int = DEFAULT_TOP_K,
        semantic_types: list[str] | None = None,
    ) -> LinkingResult:
        """
        Link a mention using document context.

        Extracts context window from the document automatically.

        Args:
            text: Full document text
            start: Start offset of mention
            end: End offset of mention
            top_k: Number of candidates to return
            semantic_types: Optional list of semantic types to filter by

        Returns:
            LinkingResult with ranked candidates
        """
        left_ctx, mention, right_ctx = extract_context_window(
            text, start, end, self._context_window
        )
        return self.link_with_context(
            mention=mention,
            left_context=left_ctx,
            right_context=right_ctx,
            top_k=top_k,
            semantic_types=semantic_types,
        )

    def link_batch(
        self,
        mentions: list[str],
        top_k: int = DEFAULT_TOP_K,
        semantic_types: list[str] | None = None,
    ) -> list[LinkingResult]:
        """
        Link multiple mentions to SNOMED-CT concepts.

        Args:
            mentions: List of mention texts to link
            top_k: Number of candidates to return per mention
            semantic_types: Optional list of semantic types to filter by

        Returns:
            List of LinkingResult objects with candidates
        """
        if not mentions:
            return []

        if self._qdrant_client is None:
            raise RuntimeError("Qdrant client not initialized. Call load() first.")

        # Build queries with entity markers
        queries = [self._build_query(m) for m in mentions]

        # Embed all queries
        embeddings = self._embed_texts(queries)

        results = []
        for i, mention in enumerate(mentions):
            candidates = self._search_and_dedupe(
                query_vector=embeddings[i],
                top_k=top_k,
                semantic_types=semantic_types,
            )
            results.append(LinkingResult(mention=mention, candidates=candidates))

        return results

    def _search_and_dedupe(
        self,
        query_vector: np.ndarray,
        top_k: int,
        semantic_types: list[str] | None = None,
    ) -> list[ConceptMatch]:
        """
        Search for candidates and deduplicate by concept_id.

        Args:
            query_vector: Query embedding
            top_k: Number of results after deduplication
            semantic_types: Optional list of semantic types to filter by

        Returns:
            List of ConceptMatch candidates
        """
        # Build filter if semantic types provided
        query_filter = None
        if semantic_types:
            query_filter = Filter(
                must=[
                    FieldCondition(
                        key="semantic_tag",
                        match=MatchAny(any=semantic_types),
                    )
                ]
            )

        # Search with high limit for deduplication
        search_results = self._qdrant_client.query_points(
            collection_name=self._collection_name,
            query=query_vector.tolist(),
            query_filter=query_filter,
            limit=self._fetch_limit,
            with_payload=True,
        )

        # Deduplicate by concept_id, keeping best score
        concept_best: dict[str, ConceptMatch] = {}

        for hit in search_results.points:
            payload = hit.payload or {}
            concept_id = payload.get("concept_id")
            if concept_id is None:
                continue

            score = float(hit.score) if hit.score else 0.0

            if concept_id not in concept_best or score > concept_best[concept_id].score:
                concept_best[concept_id] = ConceptMatch(
                    concept_id=concept_id,
                    term=payload.get("term", ""),
                    score=score,
                    semantic_tag=payload.get("semantic_tag"),
                    source=payload.get("source"),
                    matched_term=payload.get("term"),
                )

        # Sort by score and return top_k
        sorted_candidates = sorted(
            concept_best.values(), key=lambda x: x.score, reverse=True
        )
        return sorted_candidates[:top_k]

    async def check_connection(self) -> bool:
        """Check if Qdrant is reachable."""
        if self._qdrant_client is None:
            return False
        try:
            self._qdrant_client.get_collection(self._collection_name)
            return True
        except Exception:
            return False

    @property
    def is_loaded(self) -> bool:
        """Check if the service is ready."""
        return self._model is not None and self._qdrant_client is not None

    @property
    def context_window(self) -> int:
        """Get the context window size."""
        return self._context_window
