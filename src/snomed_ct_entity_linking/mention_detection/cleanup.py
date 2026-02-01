"""
Post-processing cleanup for detected mentions.

Filters out false positives based on:
- Section headers
- Excluded sections (medication lists)
- Stopwords, punctuation, digits-only
- Blacklist terms
- Lab value patterns
"""

import re
from pathlib import Path

from snomed_ct_entity_linking.mention_detection.types import CleanupResult, DetectedMention

# Section headers detected in clinical notes
SECTION_HEADERS = [
    "past medical history:",
    "allergies:",
    "history of present illness:",
    "physical exam:",
    "admission date:",
    "discharge date:",
    "attending:",
    "major surgical or invasive procedure:",
    "family history:",
    "discharge disposition:",
    "discharge condition:",
    "discharge instructions:",
    "name:",
    "unit no:",
    "social history:",
    "chief complaint:",
    "pertinent results:",
    "discharge medications:",
    "medications on admission:",
    "discharge diagnosis:",
    "followup instructions:",
    "brief hospital course:",
    "facility:",
    "impression:",
]

# Sections to exclude (produce many false positives)
EXCLUDE_SECTIONS = {
    "medications on admission:",
    "discharge medications:",
}

# Threshold for header overlap detection
HEADER_OVERLAP_THRESHOLD = 0.80


class MentionCleanup:
    """
    Cleans and filters detected mentions.

    Args:
        blacklist_path: Path to blacklist JSON file
        stopwords: Set of stopwords to filter
    """

    def __init__(
        self,
        blacklist_path: Path | None = None,
        stopwords: set[str] | None = None,
    ) -> None:
        self.blacklist: set[str] = set()
        self.stopwords: set[str] = stopwords or set()

        if blacklist_path is not None:
            self.load_blacklist(blacklist_path)

    def load_blacklist(self, path: Path) -> None:
        """Load blacklist terms from JSON file."""
        raise NotImplementedError("TODO: Implement blacklist loading")

    def cleanup(
        self,
        mentions: list[DetectedMention],
        note_text: str,
    ) -> CleanupResult:
        """
        Apply all cleanup filters to mentions.

        Args:
            mentions: List of detected mentions
            note_text: Full text of the clinical note

        Returns:
            CleanupResult with kept and dropped mentions
        """
        raise NotImplementedError("TODO: Implement cleanup pipeline")

    def _extract_section_spans(
        self, text: str
    ) -> list[tuple[int, int, str]]:
        """Extract section header positions and spans."""
        raise NotImplementedError("TODO: Implement section extraction")

    def _is_header_label(self, text: str) -> bool:
        """Check if text matches a section header."""
        raise NotImplementedError("TODO: Implement header detection")

    def _is_in_excluded_section(
        self,
        start: int,
        end: int,
        section_spans: list[tuple[int, int, str]],
    ) -> bool:
        """Check if span is within an excluded section."""
        raise NotImplementedError("TODO: Implement section checking")

    def _is_punct_or_space(self, text: str) -> bool:
        """Check if text is only punctuation/whitespace."""
        return not text.strip() or re.fullmatch(r"[\W_]+", text.strip()) is not None

    def _is_stopword(self, text: str) -> bool:
        """Check if text is a stopword."""
        return text.strip().lower() in self.stopwords

    def _is_digits_only(self, text: str) -> bool:
        """Check if text is only digits."""
        return re.fullmatch(r"\d+", text.strip()) is not None

    def _is_blacklisted(self, text: str) -> bool:
        """Check if text is in the blacklist."""
        return text.strip().lower() in self.blacklist

    def _is_lab_value_pattern(self, text: str) -> bool:
        """Check if text matches lab value patterns (e.g., Na-139)."""
        t = text.strip().lower()
        if re.fullmatch(r"[a-z]{2,10}-\d+\.?\d*", t):
            return True
        return bool(re.fullmatch(r"[a-z]{1,6}-[a-z]{1,6}-\d+\.?\d*", t))

    def _refine_span_boundaries(
        self, text: str, start: int, end: int
    ) -> tuple[int, int, bool]:
        """
        Refine span boundaries by trimming lab suffixes and trailing punctuation.

        Returns:
            (new_start, new_end, was_refined)
        """
        raise NotImplementedError("TODO: Implement boundary refinement")
