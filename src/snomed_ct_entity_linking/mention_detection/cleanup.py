"""
Post-processing cleanup for detected mentions.

Filters out false positives based on:
- Section headers
- Excluded sections (medication lists)
- Stopwords, punctuation, digits-only
- Anonymization markers (e.g., ___ in MIMIC)
- Blacklist terms
- Lab value patterns
"""

import json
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
        path = Path(path)
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                self.blacklist = {term.lower() for term in data}
            elif isinstance(data, dict) and "terms" in data:
                self.blacklist = {term.lower() for term in data["terms"]}
            else:
                raise ValueError(f"Unexpected blacklist format in {path}")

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
        kept: list[DetectedMention] = []
        dropped: list[tuple[DetectedMention, str]] = []

        # Extract section spans once
        section_spans = self._extract_section_spans(note_text)

        for mention in mentions:
            # Apply filters in order of computational cost (cheapest first)
            drop_reason = self._check_filters(mention, note_text, section_spans)

            if drop_reason:
                dropped.append((mention, drop_reason))
            else:
                kept.append(mention)

        return CleanupResult(kept=kept, dropped=dropped)

    def _check_filters(
        self,
        mention: DetectedMention,
        _note_text: str,
        section_spans: list[tuple[int, int, str]],
    ) -> str | None:
        """
        Check all filters and return the reason for dropping, or None if kept.
        """
        text = mention.text

        # 1. Check punctuation/whitespace only
        if self._is_punct_or_space(text):
            return "punct_or_space"

        # 2. Check anonymization markers (e.g., ___)
        if self._is_anon(text):
            return "anon_marker"

        # 3. Check digits only
        if self._is_digits_only(text):
            return "digits_only"

        # 4. Check stopword
        if self._is_stopword(text):
            return "stopword"

        # 5. Check blacklist
        if self._is_blacklisted(text):
            return "blacklisted"

        # 6. Check lab value pattern
        if self._is_lab_value_pattern(text):
            return "lab_value_pattern"

        # 7. Check if it's a section header
        if self._is_header_label(text):
            return "section_header"

        # 8. Check if in excluded section
        if self._is_in_excluded_section(mention.start, mention.end, section_spans):
            return "excluded_section"

        return None

    def _extract_section_spans(self, text: str) -> list[tuple[int, int, str]]:
        """
        Extract section header positions and spans.

        Returns list of (section_start, section_end, header_text).
        section_end is the start of the next section or end of document.
        """
        text_lower = text.lower()
        sections: list[tuple[int, str]] = []

        # Find all section headers
        for header in SECTION_HEADERS:
            idx = 0
            while True:
                pos = text_lower.find(header, idx)
                if pos == -1:
                    break
                sections.append((pos, header))
                idx = pos + 1

        # Sort by position
        sections.sort(key=lambda x: x[0])

        # Create spans
        spans: list[tuple[int, int, str]] = []
        for i, (pos, header) in enumerate(sections):
            # Section ends at next section or document end
            end = sections[i + 1][0] if i + 1 < len(sections) else len(text)
            spans.append((pos, end, header))

        return spans

    def _is_header_label(self, text: str) -> bool:
        """
        Check if text matches a section header.

        Uses overlap threshold to catch partial matches.
        """
        text_lower = text.lower().strip()

        for header in SECTION_HEADERS:
            header_clean = header.rstrip(":")

            # Exact match
            if text_lower in (header_clean, header):
                return True

            # Check overlap (for partial matches)
            if len(text_lower) >= 3 and len(header_clean) >= 3:
                # Check if text is a significant portion of header
                if header_clean.startswith(text_lower):
                    overlap = len(text_lower) / len(header_clean)
                    if overlap >= HEADER_OVERLAP_THRESHOLD:
                        return True
                # Check if header is a significant portion of text
                if text_lower.startswith(header_clean):
                    overlap = len(header_clean) / len(text_lower)
                    if overlap >= HEADER_OVERLAP_THRESHOLD:
                        return True

        return False

    def _is_in_excluded_section(
        self,
        start: int,
        end: int,
        section_spans: list[tuple[int, int, str]],
    ) -> bool:
        """Check if span is within an excluded section."""
        for section_start, section_end, header in section_spans:
            if header in EXCLUDE_SECTIONS and start >= section_start and end <= section_end:
                return True
        return False

    def _is_punct_or_space(self, text: str) -> bool:
        """Check if text is only punctuation/whitespace."""
        return not text.strip() or re.fullmatch(r"[\W_]+", text.strip()) is not None

    def _is_anon(self, text: str) -> bool:
        """Check if text is an anonymization marker (e.g., ___ in MIMIC)."""
        t = (text or "").strip()
        return "___" in t or re.fullmatch(r"_+", t) is not None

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
        # Pattern: 2-10 letter abbreviation followed by dash and number
        if re.fullmatch(r"[a-z]{2,10}-\d+\.?\d*", t):
            return True
        # Pattern: compound abbreviation like HCT-Hct-35
        return bool(re.fullmatch(r"[a-z]{1,6}-[a-z]{1,6}-\d+\.?\d*", t))

    def _refine_span_boundaries(self, text: str, start: int, end: int) -> tuple[int, int, bool]:
        """
        Refine span boundaries by trimming lab suffixes and trailing punctuation.

        Returns:
            (new_start, new_end, was_refined)
        """
        original_start, original_end = start, end
        span_text = text[start:end]

        # Trim trailing lab value suffix (e.g., "-139")
        lab_suffix = re.search(r"-\d+\.?\d*$", span_text)
        if lab_suffix:
            end = start + lab_suffix.start()
            span_text = text[start:end]

        # Trim trailing punctuation
        while end > start and text[end - 1] in ".,;:!?)]}>'\"":
            end -= 1

        # Trim leading punctuation
        while start < end and text[start] in "([{<'\"":
            start += 1

        was_refined = (start != original_start) or (end != original_end)
        return start, end, was_refined


# Default English stopwords relevant to clinical text
DEFAULT_CLINICAL_STOPWORDS = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "but",
    "in",
    "on",
    "at",
    "to",
    "for",
    "of",
    "with",
    "by",
    "from",
    "as",
    "is",
    "was",
    "are",
    "were",
    "been",
    "be",
    "have",
    "has",
    "had",
    "do",
    "does",
    "did",
    "will",
    "would",
    "could",
    "should",
    "may",
    "might",
    "must",
    "shall",
    "can",
    "need",
    "this",
    "that",
    "these",
    "those",
    "it",
    "its",
    "he",
    "she",
    "they",
    "his",
    "her",
    "their",
    "we",
    "our",
    "you",
    "your",
    "i",
    "me",
    "my",
    "no",
    "not",
    "yes",
    "if",
    "then",
    "else",
    "when",
    "where",
    "which",
    "what",
    "who",
    "whom",
    "how",
    "why",
    "all",
    "each",
    "every",
    "both",
    "few",
    "more",
    "most",
    "other",
    "some",
    "such",
    "any",
    "only",
    "own",
    "same",
    "so",
    "than",
    "too",
    "very",
    "just",
    "also",
    "now",
    "here",
    "there",
    "still",
    "well",
    "even",
    "back",
    "after",
    "before",
    "again",
    "further",
    "once",
    "per",
    "via",
    "etc",
    "vs",
    "ie",
    "eg",
}
