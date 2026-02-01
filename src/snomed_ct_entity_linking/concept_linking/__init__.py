"""
Concept linking module.

Links medical mentions to SNOMED-CT concepts using hybrid search
(dense SapBERT embeddings + sparse BM25).

See PRODUCTION_IMPLEMENTATION_REPORT.md for pipeline details.
"""

from snomed_ct_entity_linking.concept_linking.embedder import SapBERTEmbedder
from snomed_ct_entity_linking.concept_linking.linker import ConceptLinkerService
from snomed_ct_entity_linking.concept_linking.sparse_encoder import BM25SparseEncoder
from snomed_ct_entity_linking.concept_linking.types import ConceptMatch, LinkingResult

__all__ = [
    # Types
    "ConceptMatch",
    "LinkingResult",
    # Components
    "SapBERTEmbedder",
    "BM25SparseEncoder",
    "ConceptLinkerService",
]
