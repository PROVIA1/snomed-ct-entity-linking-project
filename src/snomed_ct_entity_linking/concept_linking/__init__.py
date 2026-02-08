"""
Concept linking module.

Links medical mentions to SNOMED-CT concepts using KRISSBERT
dense embeddings with entity markers.
"""

from snomed_ct_entity_linking.concept_linking.embedder import KRISSBERTEmbedder
from snomed_ct_entity_linking.concept_linking.linker import ConceptLinkerService
from snomed_ct_entity_linking.concept_linking.types import ConceptMatch, LinkingResult
from snomed_ct_entity_linking.concept_linking.utils import (
    ENT_END,
    ENT_START,
    NO_CONTEXT_SECTIONS,
    NOISY_SECTIONS,
    SECTION_HEADINGS,
    TYPE_TO_PARENT,
    VALID_PARENT_TYPES,
    build_query,
    extract_context_window,
    extract_sections,
    get_filter_types_for_parent,
    get_parent_type,
    get_section_for_span,
    is_noisy_section,
    wrap_with_markers,
)

__all__ = [
    # Constants
    "ENT_START",
    "ENT_END",
    "TYPE_TO_PARENT",
    "VALID_PARENT_TYPES",
    "SECTION_HEADINGS",
    "NOISY_SECTIONS",
    "NO_CONTEXT_SECTIONS",
    # Utilities
    "build_query",
    "extract_context_window",
    "wrap_with_markers",
    "extract_sections",
    "get_section_for_span",
    "is_noisy_section",
    "get_parent_type",
    "get_filter_types_for_parent",
    # Types
    "ConceptMatch",
    "LinkingResult",
    # Components
    "KRISSBERTEmbedder",
    "ConceptLinkerService",
]
