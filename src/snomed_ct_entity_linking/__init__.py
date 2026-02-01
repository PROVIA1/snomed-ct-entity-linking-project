"""
SNOMED-CT Entity Linking Library.

Core library for detecting medical mentions in clinical text and linking them to SNOMED-CT concepts.

See PRODUCTION_IMPLEMENTATION_REPORT.md for pipeline details.
"""

from snomed_ct_entity_linking.concept_linking import (
    BM25SparseEncoder,
    ConceptLinkerService,
    ConceptMatch,
    LinkingResult,
    SapBERTEmbedder,
)
from snomed_ct_entity_linking.mention_detection import (
    CleanupResult,
    DetectedMention,
    DictionarySpotter,
    GLiNERDetector,
    MentionCleanup,
)
from snomed_ct_entity_linking.pipeline import (
    EntityLinkingPipeline,
    ExtractionResult,
    LinkedEntity,
)
from snomed_ct_entity_linking.snomed import SnomedConcept, SnomedService

__version__ = "0.1.0"

__all__ = [
    # Version
    "__version__",
    # Pipeline
    "EntityLinkingPipeline",
    "ExtractionResult",
    "LinkedEntity",
    # Mention Detection
    "GLiNERDetector",
    "DictionarySpotter",
    "MentionCleanup",
    "DetectedMention",
    "CleanupResult",
    # Concept Linking
    "SapBERTEmbedder",
    "BM25SparseEncoder",
    "ConceptLinkerService",
    "ConceptMatch",
    "LinkingResult",
    # SNOMED
    "SnomedService",
    "SnomedConcept",
]
