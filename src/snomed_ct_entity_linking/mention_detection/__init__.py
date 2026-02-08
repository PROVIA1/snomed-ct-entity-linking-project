"""
Mention detection module.

Detects medical entity mentions in clinical text using an ensemble of:
- GLiNER (neural)
- Aho-Corasick dictionary spotter

See PRODUCTION_IMPLEMENTATION_REPORT.md for pipeline details.
"""

from snomed_ct_entity_linking.mention_detection.blacklist import (
    load_blacklist,
    save_blacklist,
)
from snomed_ct_entity_linking.mention_detection.cleanup import (
    MentionCleanup,
    TRAILING_PATTERNS,
)
from snomed_ct_entity_linking.mention_detection.dictionary_spotter import (
    DEFAULT_BOUNDARY,
    DictionarySpotter,
)
from snomed_ct_entity_linking.mention_detection.gliner_detector import GLiNERDetector
from snomed_ct_entity_linking.mention_detection.span_merger import (
    deduplicate_exact,
    deduplicate_overlapping,
    merge_spans,
)
from snomed_ct_entity_linking.mention_detection.types import (
    CleanupResult,
    DetectedMention,
)

__all__ = [
    # Types
    "DetectedMention",
    "CleanupResult",
    # Detectors
    "GLiNERDetector",
    "DictionarySpotter",
    # Processing
    "MentionCleanup",
    "merge_spans",
    "deduplicate_exact",
    "deduplicate_overlapping",
    # Blacklist
    "load_blacklist",
    "save_blacklist",
    # Constants (from research alignment)
    "DEFAULT_BOUNDARY",
    "TRAILING_PATTERNS",
]
