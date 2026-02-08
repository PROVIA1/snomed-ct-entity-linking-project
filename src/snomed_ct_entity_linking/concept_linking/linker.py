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
from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue
from transformers import AutoModel, AutoTokenizer

from snomed_ct_entity_linking.concept_linking.types import ConceptMatch, LinkingResult
from snomed_ct_entity_linking.concept_linking.utils import (
    add_entity_markers_to_tokenizer,
    build_query,
    extract_context_window,
    extract_sections,
    get_device,
    get_filter_types_for_parent,
    get_parent_type,
    get_section_for_span,
    is_noisy_section,
)
from snomed_ct_entity_linking.config import get_config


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
        collection_name: str | None = None,
        device: torch.device | None = None,
        context_window: int | None = None,
        fetch_limit: int | None = None,
    ):
        """
        Initialize the service.

        Args:
            tokenizer: Pre-loaded tokenizer
            model: Pre-loaded embedding model
            qdrant_client: Pre-configured Qdrant client
            collection_name: Name of the Qdrant collection (default from config)
            device: Device for model inference
            context_window: Number of words on each side for context (default from config)
            fetch_limit: Number of candidates to fetch before deduplication (default from config)
        """
        config = get_config()

        self._tokenizer = tokenizer
        self._model = model
        self._qdrant_client = qdrant_client
        self._collection_name = collection_name or config.qdrant.collection
        self._device = device or torch.device("cpu")
        self._context_window = context_window or config.search.context_window
        self._fetch_limit = fetch_limit or config.search.fetch_limit

    @classmethod
    def load(
        cls,
        model_name: str | None = None,
        qdrant_url: str | None = None,
        qdrant_api_key: str | None = None,
        collection_name: str | None = None,
        device: str | None = None,
        context_window: int | None = None,
        fetch_limit: int | None = None,
    ) -> "ConceptLinkerService":
        """
        Load the KRISSBERT model and connect to Qdrant.

        All parameters default to values from config.yaml.

        Args:
            model_name: HuggingFace model ID for KRISSBERT
            qdrant_url: Qdrant server URL
            qdrant_api_key: Qdrant API key
            collection_name: Name of the Qdrant collection
            device: Device to run on ('cuda', 'mps', 'cpu', or None for auto)
            context_window: Number of words on each side for context
            fetch_limit: Number of candidates to fetch before deduplication

        Returns:
            Initialized ConceptLinkerService
        """
        config = get_config()

        # Apply config defaults
        model_name = model_name or config.models.krissbert
        qdrant_url = qdrant_url or config.qdrant.url
        qdrant_api_key = qdrant_api_key or config.qdrant.api_key
        collection_name = collection_name or config.qdrant.collection
        context_window = context_window or config.search.context_window
        fetch_limit = fetch_limit or config.search.fetch_limit

        # Auto-select device
        device_obj = get_device(device)

        # Load tokenizer and model
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name)

        # Add entity markers as special tokens
        add_entity_markers_to_tokenizer(tokenizer, model)

        model.to(device_obj)
        model.eval()

        # Connect to Qdrant
        qdrant_client = QdrantClient(
            url=qdrant_url,
            api_key=qdrant_api_key,
            timeout=config.qdrant.timeout,
        )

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
        return build_query(mention, left_context, right_context)

    @torch.inference_mode()
    def _embed_texts(
        self, texts: list[str], max_length: int | None = None, batch_size: int | None = None
    ) -> np.ndarray:
        """
        Embed a list of texts using KRISSBERT.

        Args:
            texts: List of texts to embed (should have entity markers)
            max_length: Maximum token length (default from config)
            batch_size: Batch size for inference (default from config)

        Returns:
            numpy array of shape (len(texts), embedding_dim)
        """
        if self._model is None or self._tokenizer is None:
            raise RuntimeError("Model not loaded. Call load() first.")

        config = get_config()
        max_length = max_length or config.search.max_length
        batch_size = batch_size or config.processing.batch_size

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
        top_k: int | None = None,
        semantic_types: list[str] | None = None,
        graph_type: str | None = None,
        exclude_train: bool = False,
    ) -> LinkingResult:
        """
        Link a single mention to SNOMED-CT concepts.

        Args:
            mention: Mention text to link
            top_k: Number of candidates to return (default from config)
            semantic_types: Optional list of semantic types to filter by
            graph_type: Optional entity type (e.g., "disorder") to infer semantic_types
            exclude_train: Exclude training prototypes from search

        Returns:
            LinkingResult with ranked candidates

        Note:
            This wraps the mention with entity markers.
            For context-aware linking, use link_with_context().
        """
        # Infer semantic types from graph_type if provided
        if semantic_types is None and graph_type:
            parent = get_parent_type(graph_type)
            if parent:
                semantic_types = get_filter_types_for_parent(parent)

        results = self.link_batch(
            [mention],
            top_k=top_k,
            semantic_types=semantic_types,
            exclude_train=exclude_train,
        )
        return results[0] if results else LinkingResult(mention=mention, candidates=[])

    def link_with_context(
        self,
        mention: str,
        left_context: str = "",
        right_context: str = "",
        top_k: int | None = None,
        semantic_types: list[str] | None = None,
        graph_type: str | None = None,
        exclude_train: bool = False,
    ) -> LinkingResult:
        """
        Link a mention with surrounding context.

        Args:
            mention: Mention text to link
            left_context: Context before the mention
            right_context: Context after the mention
            top_k: Number of candidates to return (default from config)
            semantic_types: Optional list of semantic types to filter by
            graph_type: Optional entity type (e.g., "disorder") to infer semantic_types
            exclude_train: Exclude training prototypes from search

        Returns:
            LinkingResult with ranked candidates
        """
        top_k = top_k or get_config().search.top_k

        # Infer semantic types from graph_type if provided
        if semantic_types is None and graph_type:
            parent = get_parent_type(graph_type)
            if parent:
                semantic_types = get_filter_types_for_parent(parent)

        query = self._build_query(mention, left_context, right_context)
        embedding = self._embed_texts([query])[0]

        candidates = self._search_and_dedupe(
            query_vector=embedding,
            top_k=top_k,
            semantic_types=semantic_types,
            exclude_train=exclude_train,
        )

        return LinkingResult(mention=mention, candidates=candidates)

    def link_from_document(
        self,
        text: str,
        start: int,
        end: int,
        top_k: int | None = None,
        semantic_types: list[str] | None = None,
        graph_type: str | None = None,
        exclude_train: bool = False,
        filter_noisy_sections: bool = False,
    ) -> LinkingResult | None:
        """
        Link a mention using document context.

        Extracts context window from the document automatically.

        Args:
            text: Full document text
            start: Start offset of mention
            end: End offset of mention
            top_k: Number of candidates to return (default from config)
            semantic_types: Optional list of semantic types to filter by
            graph_type: Optional entity type (e.g., "disorder") to infer semantic_types
            exclude_train: Exclude training prototypes from search
            filter_noisy_sections: Skip mentions in noisy sections (Name, Dates, etc.)

        Returns:
            LinkingResult with ranked candidates, or None if in noisy section
        """
        # Check if in noisy section
        if filter_noisy_sections:
            sections = extract_sections(text)
            section = get_section_for_span(sections, start, end)
            if is_noisy_section(section):
                return None

        left_ctx, mention, right_ctx = extract_context_window(
            text, start, end, self._context_window
        )
        return self.link_with_context(
            mention=mention,
            left_context=left_ctx,
            right_context=right_ctx,
            top_k=top_k,
            semantic_types=semantic_types,
            graph_type=graph_type,
            exclude_train=exclude_train,
        )

    def link_batch(
        self,
        mentions: list[str],
        top_k: int | None = None,
        semantic_types: list[str] | None = None,
        graph_types: list[str] | None = None,
        exclude_train: bool = False,
    ) -> list[LinkingResult]:
        """
        Link multiple mentions to SNOMED-CT concepts.

        Args:
            mentions: List of mention texts to link
            top_k: Number of candidates to return per mention (default from config)
            semantic_types: Optional list of semantic types to filter by (applies to all)
            graph_types: Optional list of entity types per mention (for individual filtering)
            exclude_train: Exclude training prototypes from search

        Returns:
            List of LinkingResult objects with candidates
        """
        if not mentions:
            return []

        if self._qdrant_client is None:
            raise RuntimeError("Qdrant client not initialized. Call load() first.")

        top_k = top_k or get_config().search.top_k

        # Build queries with entity markers
        queries = [self._build_query(m) for m in mentions]

        # Embed all queries
        embeddings = self._embed_texts(queries)

        results = []
        for i, mention in enumerate(mentions):
            # Per-mention semantic type filtering
            mention_semantic_types = semantic_types
            if graph_types and i < len(graph_types) and graph_types[i]:
                parent = get_parent_type(graph_types[i])
                if parent:
                    mention_semantic_types = get_filter_types_for_parent(parent)

            candidates = self._search_and_dedupe(
                query_vector=embeddings[i],
                top_k=top_k,
                semantic_types=mention_semantic_types,
                exclude_train=exclude_train,
            )
            results.append(LinkingResult(mention=mention, candidates=candidates))

        return results

    def _search_and_dedupe(
        self,
        query_vector: np.ndarray,
        top_k: int,
        semantic_types: list[str] | None = None,
        exclude_train: bool = False,
    ) -> list[ConceptMatch]:
        """
        Search for candidates and deduplicate by concept_id.

        Args:
            query_vector: Query embedding
            top_k: Number of results after deduplication
            semantic_types: Optional list of semantic types to filter by
            exclude_train: Exclude training prototypes from search (avoid data leakage)

        Returns:
            List of ConceptMatch candidates
        """
        # Build filter conditions
        must_conditions = []
        must_not_conditions = []

        # Add semantic type filter
        if semantic_types:
            must_conditions.append(
                FieldCondition(
                    key="semantic_tag",
                    match=MatchAny(any=semantic_types),
                )
            )

        # Exclude training data if requested
        if exclude_train:
            must_not_conditions.append(
                FieldCondition(
                    key="source",
                    match=MatchValue(value="train_data"),
                )
            )
            # Also exclude train_prototype (used in research indexer)
            must_not_conditions.append(
                FieldCondition(
                    key="source",
                    match=MatchValue(value="train_prototype"),
                )
            )

        # Build combined filter
        query_filter = None
        if must_conditions or must_not_conditions:
            query_filter = Filter(
                must=must_conditions if must_conditions else None,
                must_not=must_not_conditions if must_not_conditions else None,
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
        sorted_candidates = sorted(concept_best.values(), key=lambda x: x.score, reverse=True)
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
