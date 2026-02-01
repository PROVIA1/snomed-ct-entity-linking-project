"""
SNOMED-CT Entity Linking Library.

Core library for detecting medical mentions in clinical text and linking them to SNOMED-CT concepts.
"""

from snomed_ct_entity_linking.concept_linking import ConceptLinkerService
from snomed_ct_entity_linking.snomed import SnomedService

__version__ = "0.1.0"

__all__ = [
    "ConceptLinkerService",
    "SnomedService",
    "__version__",
]
