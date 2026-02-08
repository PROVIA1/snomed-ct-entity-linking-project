"""
Concept linking module.

Links medical mentions to SNOMED-CT concepts using KRISSBERT
dense embeddings with entity markers.
"""

from snomed_ct_entity_linking.concept_linking.embedder import KRISSBERTEmbedder
from snomed_ct_entity_linking.concept_linking.linker import ConceptLinkerService
from snomed_ct_entity_linking.concept_linking.types import ConceptMatch, LinkingResult

__all__ = [
    # Types
    "ConceptMatch",
    "LinkingResult",
    # Components
    "KRISSBERTEmbedder",
    "ConceptLinkerService",
]
