"""
SNOMED-CT Entity Linking Library.

Core library for detecting medical mentions in clinical text and linking them to SNOMED-CT concepts.

Uses KRISSBERT embeddings with entity markers for concept linking.
Configuration is loaded from config.yaml (see config module).
"""

from snomed_ct_entity_linking.concept_linking import (
    ConceptLinkerService,
    ConceptMatch,
    KRISSBERTEmbedder,
    LinkingResult,
)
from snomed_ct_entity_linking.config import Config, get_config, load_config, set_config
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
    # Config
    "Config",
    "get_config",
    "load_config",
    "set_config",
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
    "KRISSBERTEmbedder",
    "ConceptLinkerService",
    "ConceptMatch",
    "LinkingResult",
    # SNOMED
    "SnomedService",
    "SnomedConcept",
]
