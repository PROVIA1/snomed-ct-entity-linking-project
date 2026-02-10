"""Entity linking module for SNOMED CT.

This module provides the high-level EntityLinker class for linking
clinical mention spans to SNOMED CT concepts using KRISSBERT embeddings
and Qdrant vector search.

Key components:
- EntityLinker: Main class for mention-to-concept linking
- Type filtering utilities: get_parent_type(), get_filter_types_for_mention()
- LinkingCandidate, LinkedMention: Result types
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from tqdm import tqdm

from .config import load_config
from .constants import (
    DEFAULT_CONTEXT_WINDOW,
    NOISY_SECTIONS,
    TYPE_TO_PARENT,
)
from .embedding import KrissbertEncoder
from .types import LinkedMention, LinkingCandidate
from .utils import extract_context_window, extract_sections, get_section_for_span
from .vector_store import (
    connect_qdrant,
    get_collection_info,
    search_batch,
    search_filtered,
)


def get_parent_type(type_str: str | None) -> str | None:
    """
    Map a semantic type string to its parent category.

    SNOMED has many specific semantic types (disorder, finding, procedure,
    regime/therapy, etc.) that can be grouped into parent categories
    for filtering purposes.

    Args:
        type_str: Semantic type string (e.g., "disorder", "regime/therapy")

    Returns:
        Parent type ("procedure", "body structure", or "finding"), or None

    Example:
        >>> get_parent_type("disorder")
        'finding'
        >>> get_parent_type("regime/therapy")
        'procedure'
    """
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


def get_filter_types_for_mention(mention_type: str | None) -> list[str] | None:
    """
    Get the list of semantic_tag values to filter on for a mention type.

    Given a mention's predicted type, returns the list of SNOMED semantic
    tags that should be included in the filtered search.

    Args:
        mention_type: Predicted type of the mention

    Returns:
        List of semantic tags to filter on, or None for unfiltered search

    Example:
        >>> get_filter_types_for_mention("procedure")
        ['procedure', 'regime/therapy']
        >>> get_filter_types_for_mention("finding")
        ['finding', 'disorder']
    """
    parent = get_parent_type(mention_type)
    if parent is None:
        return None

    type_mappings = {
        "procedure": ["procedure", "regime/therapy"],
        "body structure": ["body structure", "morphologic abnormality", "cell structure"],
        "finding": ["finding", "disorder"],
    }
    return type_mappings.get(parent)


class EntityLinker:
    """
    Links clinical mentions to SNOMED CT concepts.

    Uses KRISSBERT embeddings with entity markers and Qdrant vector search
    to find the most similar SNOMED concepts for each mention span.

    Attributes:
        encoder: KrissbertEncoder instance
        client: Qdrant client
        collection_name: Name of Qdrant collection
        context_window: Number of context words on each side

    Example:
        >>> linker = EntityLinker()
        >>> mentions = pd.DataFrame({
        ...     "note_id": ["1"],
        ...     "start": [10],
        ...     "end": [20],
        ... })
        >>> notes = pd.DataFrame({
        ...     "note_id": ["1"],
        ...     "text": ["Patient has chest pain and fever."],
        ... })
        >>> results = linker.link(mentions, notes, topk=5)
    """

    def __init__(
        self,
        encoder: KrissbertEncoder | None = None,
        qdrant_client=None,
        collection_name: str | None = None,
        context_window: int = DEFAULT_CONTEXT_WINDOW,
    ):
        """
        Initialize the entity linker.

        Args:
            encoder: KrissbertEncoder instance. Created automatically if None.
            qdrant_client: Qdrant client. Connected automatically if None.
            collection_name: Qdrant collection name. Falls back to config.
            context_window: Number of context words on each side of mention.
        """
        config = load_config()

        self.encoder = encoder or KrissbertEncoder()
        self.client = qdrant_client or connect_qdrant()
        self.collection_name = collection_name or config.infrastructure.qdrant_collection
        self.context_window = context_window

        # Verify collection exists
        get_collection_info(self.client, self.collection_name)

    def link(
        self,
        mentions: pd.DataFrame,
        notes: pd.DataFrame,
        topk: int = 10,
        batch_size: int = 256,
        filter_noisy_sections: bool = False,
        show_progress: bool = True,
    ) -> list[LinkedMention]:
        """
        Link mentions to SNOMED concepts.

        Args:
            mentions: DataFrame with columns: note_id, start, end
            notes: DataFrame with columns: note_id, text
            topk: Number of candidate concepts per mention
            batch_size: Batch size for encoding and search
            filter_noisy_sections: Skip mentions in noisy sections
            show_progress: Show progress bars

        Returns:
            List of LinkedMention objects with candidates
        """
        mentions = mentions.copy()

        # Pre-compute sections for all notes
        note_sections: dict[str, dict[str, tuple]] = {}
        note_texts: dict[str, str] = {}

        for _, row in notes.iterrows():
            note_id = str(row["note_id"])
            text = row.get("text", "")
            note_texts[note_id] = text
            if text:
                note_sections[note_id] = extract_sections(text)
            else:
                note_sections[note_id] = {}

        # Build query triples
        query_triples: list[tuple[str, str, str]] = []
        mention_data: list[dict[str, Any]] = []

        for _, row in mentions.iterrows():
            note_id = str(row.get("note_id", ""))
            text = note_texts.get(note_id, "")
            sections = note_sections.get(note_id, {})

            try:
                start = int(row.get("start", 0))
                end = int(row.get("end", 0))
            except (ValueError, TypeError):
                start, end = 0, 0

            # Get section
            section = get_section_for_span(sections, start, end) if text else None

            # Extract context and mention
            if text and start >= 0 and end > start and end <= len(text):
                left_ctx, mention_text, right_ctx = extract_context_window(
                    text, start, end, self.context_window
                )
                context_used = True
            else:
                mention_text = ""
                left_ctx, right_ctx = "", ""
                context_used = False

            query_triples.append((left_ctx, mention_text, right_ctx))
            mention_data.append(
                {
                    "note_id": note_id,
                    "start": start,
                    "end": end,
                    "mention": mention_text,
                    "section": section,
                    "context_used": context_used,
                }
            )

        # Encode all queries
        if show_progress:
            print(f"Encoding {len(query_triples):,} queries...")

        embeddings = self.encoder.encode(
            query_triples,
            batch_size=batch_size,
            show_progress=show_progress,
        )

        # Batch search
        if show_progress:
            print(f"Searching Qdrant in batches of {batch_size}...")

        all_candidates: list[list[dict]] = []
        iterator = range(0, len(embeddings), batch_size)
        if show_progress:
            iterator = tqdm(iterator, desc="Batch search")

        for batch_start in iterator:
            batch_end = min(batch_start + batch_size, len(embeddings))
            batch_vecs = [embeddings[i] for i in range(batch_start, batch_end)]
            batch_results = search_batch(
                self.client,
                self.collection_name,
                batch_vecs,
                topk=topk,
            )
            all_candidates.extend(batch_results)

        # Build results
        results: list[LinkedMention] = []

        for i, data in enumerate(mention_data):
            # Skip noisy sections if requested
            if filter_noisy_sections and data["section"] in NOISY_SECTIONS:
                results.append(
                    LinkedMention(
                        note_id=data["note_id"],
                        start=data["start"],
                        end=data["end"],
                        mention=data["mention"],
                        candidates=[],
                        section=data["section"],
                        context_used=data["context_used"],
                    )
                )
                continue

            # Build candidates
            candidates = [
                LinkingCandidate(
                    concept_id=c["concept_id"],
                    score=c["score"],
                    matched_term=c["matched_term"],
                    semantic_tag=c.get("semantic_tag"),
                    source=c.get("source", "snomed"),
                )
                for c in all_candidates[i]
            ]

            results.append(
                LinkedMention(
                    note_id=data["note_id"],
                    start=data["start"],
                    end=data["end"],
                    mention=data["mention"],
                    candidates=candidates,
                    section=data["section"],
                    context_used=data["context_used"],
                )
            )

        return results

    def link_text(
        self,
        text: str,
        topk: int = 10,
    ) -> list[LinkingCandidate]:
        """
        Link a single text/term to SNOMED concepts (no context).

        Useful for interactive lookups or term normalization.

        Args:
            text: Term or phrase to link
            topk: Number of candidates to return

        Returns:
            List of LinkingCandidate objects

        Example:
            >>> linker = EntityLinker()
            >>> candidates = linker.link_text("myocardial infarction")
            >>> candidates[0].concept_id
            '22298006'
        """
        # Encode with no context
        vector = self.encoder.encode_terms([text])[0]

        # Search
        from .vector_store import search_vectors

        results = search_vectors(
            self.client,
            self.collection_name,
            vector,
            topk=topk,
        )

        return [
            LinkingCandidate(
                concept_id=r["concept_id"],
                score=r["score"],
                matched_term=r["matched_term"],
                semantic_tag=r.get("semantic_tag"),
                source=r.get("source", "snomed"),
            )
            for r in results
        ]

    def link_text_filtered(
        self,
        text: str,
        semantic_type: str,
        topk: int = 10,
    ) -> list[LinkingCandidate]:
        """
        Link a single text with semantic type filtering.

        Args:
            text: Term or phrase to link
            semantic_type: Type to filter by (e.g., "procedure", "finding")
            topk: Number of candidates to return

        Returns:
            List of LinkingCandidate objects filtered by type
        """
        filter_types = get_filter_types_for_mention(semantic_type)
        if filter_types is None:
            return self.link_text(text, topk)

        vector = self.encoder.encode_terms([text])[0]

        results = search_filtered(
            self.client,
            self.collection_name,
            vector,
            semantic_types=filter_types,
            topk=topk,
        )

        return [
            LinkingCandidate(
                concept_id=r["concept_id"],
                score=r["score"],
                matched_term=r["matched_term"],
                semantic_tag=r.get("semantic_tag"),
                source=r.get("source", "snomed"),
            )
            for r in results
        ]
