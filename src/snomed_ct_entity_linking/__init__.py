"""SNOMED-CT Entity Linking Library.

This library provides tools for:
- Stage 1: Mention detection (GLiNER, Aho-Corasick)
- Stage 2: Entity linking (KRISSBERT + Qdrant vector search)

Stage 1 Components:
- SpanFilter: Filter and clean detected spans
- merge_predictions: Combine predictions from multiple sources
- Gliner, AhoCorasickSpotter: Mention detection models

Stage 2 Components:
- KrissbertEncoder: Encode mentions with entity markers
- EntityLinker: Link mentions to SNOMED concepts
- SnomedIndexBuilder: Build vector index from SNOMED data
"""

__version__ = "0.1.0"

# =============================================================================
# Stage 1: Preprocessing and Mention Detection
# =============================================================================

# Preprocessing
from .preprocessing import SpanFilter, SpanFilterConfig

# Merging
from .merging import merge_predictions, deduplicate_spans, normalize_prediction_schema

# Blacklist
from .blacklist import (
    generate_blacklist,
    compute_term_precision,
    compute_span_iou,
    filter_by_blacklist,
    load_blacklist,
    save_blacklist,
)

# Mention Detection
from .mention_detection import Gliner, AhoCorasickSpotter

# =============================================================================
# Stage 2: Entity Linking
# =============================================================================

# Types
from .types import (
    LinkingCandidate,
    LinkedMention,
    IndexedTerm,
)

# Embedding
from .embedding import (
    KrissbertEncoder,
    pack_krissbert,
    pack_krissbert_no_context,
    encode_mentions,
)

# Vector Store
from .vector_store import (
    connect_qdrant,
    ensure_collection,
    upsert_vectors,
    search_vectors,
    search_batch,
    search_filtered,
    dedupe_by_concept,
    make_point_id,
    get_collection_info,
)

# Entity Linking
from .entity_linking import (
    EntityLinker,
    get_parent_type,
    get_filter_types_for_mention,
)

# Indexing
from .indexing import (
    SnomedIndexBuilder,
    load_snomed_terms_for_indexing,
    load_train_mentions_with_context,
    load_athena_synonyms,
    generate_ontology_pseudosentences,
)

# =============================================================================
# Utilities and Data
# =============================================================================

from .utils import (
    extract_context_window,
    extract_sections,
    get_section_for_span,
    norm_optional,
    clean_mention,
    get_device,
)

from .data import (
    extract_snomed_terms,
    save_to_parquet,
    load_terms_from_parquet,
    load_snomed_rf2_data,
    load_notes,
    load_annotations,
    is_fsn_pattern,
)

from .config import load_config, Config

# =============================================================================
# Public API
# =============================================================================

__all__ = [
    # Stage 1: Preprocessing
    "SpanFilter",
    "SpanFilterConfig",
    "merge_predictions",
    "deduplicate_spans",
    "normalize_prediction_schema",
    "generate_blacklist",
    "compute_term_precision",
    "compute_span_iou",
    "filter_by_blacklist",
    "load_blacklist",
    "save_blacklist",
    "Gliner",
    "AhoCorasickSpotter",
    # Stage 2: Types
    "LinkingCandidate",
    "LinkedMention",
    "IndexedTerm",
    # Stage 2: Embedding
    "KrissbertEncoder",
    "pack_krissbert",
    "pack_krissbert_no_context",
    "encode_mentions",
    # Stage 2: Vector Store
    "connect_qdrant",
    "ensure_collection",
    "upsert_vectors",
    "search_vectors",
    "search_batch",
    "search_filtered",
    "dedupe_by_concept",
    "make_point_id",
    "get_collection_info",
    # Stage 2: Entity Linking
    "EntityLinker",
    "get_parent_type",
    "get_filter_types_for_mention",
    # Stage 2: Indexing
    "SnomedIndexBuilder",
    "load_snomed_terms_for_indexing",
    "load_train_mentions_with_context",
    "load_athena_synonyms",
    "generate_ontology_pseudosentences",
    # Utilities
    "extract_context_window",
    "extract_sections",
    "get_section_for_span",
    "norm_optional",
    "clean_mention",
    "get_device",
    # Data
    "extract_snomed_terms",
    "save_to_parquet",
    "load_terms_from_parquet",
    "load_snomed_rf2_data",
    "load_notes",
    "load_annotations",
    "is_fsn_pattern",
    # Config
    "load_config",
    "Config",
]
