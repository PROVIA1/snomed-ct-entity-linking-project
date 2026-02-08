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
    build_query,
    extract_context_window,
    wrap_with_markers,
)

__all__ = [
    # Constants
    "ENT_START",
    "ENT_END",
    # Utilities
    "build_query",
    "extract_context_window",
    "wrap_with_markers",
    # Types
    "ConceptMatch",
    "LinkingResult",
    # Components
    "KRISSBERTEmbedder",
    "ConceptLinkerService",
]
