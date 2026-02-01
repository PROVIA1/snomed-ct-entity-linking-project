"""
Concept linking module - links mentions to SNOMED-CT concepts via embeddings and vector search.
"""

from snomed_ct_entity_linking.concept_linking.linker import (
    ConceptLinkerService,
    ConceptMatch,
    LinkingResult,
)

__all__ = [
    "ConceptLinkerService",
    "ConceptMatch",
    "LinkingResult",
]
