"""Filter noisy span predictions before downstream processing.

This module provides configurable filtering for span predictions,
removing common sources of noise in clinical NER:
- Stopwords (common words with low clinical value)
- Anonymous patterns ("___" redaction markers)
- Punctuation-only spans
- Numeric-only spans
- Lab value patterns ("Na-139", "K-4.2")
- Section headers
- Predictions in excluded sections (e.g., medication lists)

Usage:
    >>> from snomed_ct_entity_linking.preprocessing import SpanFilter, SpanFilterConfig
    >>> config = SpanFilterConfig(filter_stopwords=True, filter_headers=True)
    >>> filter = SpanFilter(config)
    >>> kept, dropped = filter.filter(spans, notes)
"""

import re
from collections.abc import Callable
from dataclasses import dataclass, field

try:
    from nltk.corpus import stopwords

    NLTK_STOPWORDS: set[str] = set(stopwords.words("english"))
except (ImportError, LookupError):
    # Fallback if NLTK not available or data not downloaded
    NLTK_STOPWORDS: set[str] = {
        "i",
        "me",
        "my",
        "myself",
        "we",
        "our",
        "ours",
        "ourselves",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
        "he",
        "him",
        "his",
        "himself",
        "she",
        "her",
        "hers",
        "herself",
        "it",
        "its",
        "itself",
        "they",
        "them",
        "their",
        "theirs",
        "themselves",
        "what",
        "which",
        "who",
        "whom",
        "this",
        "that",
        "these",
        "those",
        "am",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "have",
        "has",
        "had",
        "having",
        "do",
        "does",
        "did",
        "doing",
        "a",
        "an",
        "the",
        "and",
        "but",
        "if",
        "or",
        "because",
        "as",
        "until",
        "while",
        "of",
        "at",
        "by",
        "for",
        "with",
        "about",
        "against",
        "between",
        "into",
        "through",
        "during",
        "before",
        "after",
        "above",
        "below",
        "to",
        "from",
        "up",
        "down",
        "in",
        "out",
        "on",
        "off",
        "over",
        "under",
        "again",
        "further",
        "then",
        "once",
        "here",
        "there",
        "when",
        "where",
        "why",
        "how",
        "all",
        "each",
        "few",
        "more",
        "most",
        "other",
        "some",
        "such",
        "no",
        "nor",
        "not",
        "only",
        "own",
        "same",
        "so",
        "than",
        "too",
        "very",
        "s",
        "t",
        "can",
        "will",
        "just",
        "don",
        "should",
        "now",
    }


# =============================================================================
# Constants
# =============================================================================

DEFAULT_SECTION_HEADERS = [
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
    "___ on admission:",
    "discharge diagnosis:",
    "followup instructions:",
    "brief hospital course:",
    "facility:",
    "impression:",
]

DEFAULT_EXCLUDED_SECTIONS = {
    "medications on admission:",
    "___ on admission:",
    "discharge medications:",
}

# Regex patterns
PUNCT_OR_SPACE_PATTERN = re.compile(r"[\W_]+$")
UNDERSCORE_PATTERN = re.compile(r"_+$")
DIGITS_ONLY_PATTERN = re.compile(r"\d+$")
ALPHA_ONLY_PATTERN = re.compile(r"[a-z]+$")
LAB_VALUE_PATTERN_1 = re.compile(r"[a-z]{2,10}-\d+\.?\d*$", re.IGNORECASE)
LAB_VALUE_PATTERN_2 = re.compile(r"[a-z]{1,6}-[a-z]{1,6}-\d+\.?\d*$", re.IGNORECASE)


# =============================================================================
# Configuration
# =============================================================================


@dataclass
class SpanFilterConfig:
    """Configuration for span filtering.

    Each filter can be individually enabled/disabled. The filter
    runs in order: stopwords, anonymous, punctuation, digits,
    lab values, headers, excluded sections.

    Attributes:
        filter_headers: Remove spans that overlap with section headers.
        filter_stopwords: Remove common English stopwords.
        filter_anonymous: Remove "___ " redaction patterns.
        filter_punctuation: Remove punctuation/whitespace-only spans.
        filter_digits_only: Remove pure numeric spans.
        filter_lab_values: Remove lab value patterns like "Na-139".
        filter_excluded_sections: Remove spans in medication sections etc.
        header_overlap_threshold: Minimum overlap fraction with header to filter.
        section_headers: List of section header strings (lowercase).
        excluded_sections: Set of section names to exclude spans from.
        blacklist: Optional set of blacklisted terms.
    """

    filter_headers: bool = True
    filter_stopwords: bool = True
    filter_anonymous: bool = True
    filter_punctuation: bool = True
    filter_digits_only: bool = True
    filter_lab_values: bool = True
    filter_excluded_sections: bool = True
    header_overlap_threshold: float = 0.80
    section_headers: list[str] = field(default_factory=lambda: DEFAULT_SECTION_HEADERS.copy())
    excluded_sections: set[str] = field(default_factory=lambda: DEFAULT_EXCLUDED_SECTIONS.copy())
    blacklist: set[str] = field(default_factory=set)


# =============================================================================
# Helper Functions
# =============================================================================


def _normalize(text: str) -> str:
    """Normalize text: lowercase and strip whitespace."""
    return text.lower().strip()


def _is_punct_or_space(text: str) -> bool:
    """Check if text contains only punctuation, whitespace, or underscores."""
    return bool(PUNCT_OR_SPACE_PATTERN.fullmatch(text))


def _is_anon(text: str) -> bool:
    """Check if text is an anonymization pattern (contains '___')."""
    if "___" in text:
        return True
    return bool(UNDERSCORE_PATTERN.fullmatch(text))


def _is_stopword(text: str) -> bool:
    """Check if text is a stopword (single alphabetic word only)."""
    normalized = text.lower().strip()
    # Only check pure alphabetic words
    if not ALPHA_ONLY_PATTERN.fullmatch(normalized):
        return False
    return normalized in NLTK_STOPWORDS


def _is_digits_only(text: str) -> bool:
    """Check if text contains only digits."""
    return bool(DIGITS_ONLY_PATTERN.fullmatch(text.strip()))


def _is_lab_value_pattern(text: str) -> bool:
    """Check if text matches lab value patterns like 'Na-139' or 'wbc-rbc-12.5'."""
    normalized = text.strip()
    return bool(
        LAB_VALUE_PATTERN_1.fullmatch(normalized) or LAB_VALUE_PATTERN_2.fullmatch(normalized)
    )


def _is_blacklisted(text: str, blacklist: set[str]) -> bool:
    """Check if text is in the blacklist."""
    return _normalize(text) in blacklist


def _is_header_label(text: str, section_headers: list[str]) -> bool:
    """Check if text is a section header label.

    Checks if the normalized text (with trailing colon stripped) matches
    any section header. This catches cases like "allergies" or "allergies:"
    being predicted as clinical entities.

    Args:
        text: The span text to check.
        section_headers: List of section header strings.

    Returns:
        True if text matches a section header (with or without colon).
    """
    # Normalize and strip trailing colon for matching
    normalized = text.lower().strip().rstrip(":")

    # Build header set with colons stripped (done each call, could be cached)
    header_set = {h.lower().strip().rstrip(":") for h in section_headers}

    return normalized in header_set


# =============================================================================
# Section Detection
# =============================================================================


def _extract_section_hits(
    text: str,
    section_headers: list[str],
) -> list[tuple[int, int, str]]:
    """Find all section header occurrences in text.

    Args:
        text: The full note text (will be lowercased for matching).
        section_headers: List of section header strings to find.

    Returns:
        List of (start, end, header_name) tuples for each match.
    """
    text_lower = text.lower()
    hits = []

    for header in section_headers:
        header_lower = header.lower()
        start = 0
        while True:
            idx = text_lower.find(header_lower, start)
            if idx == -1:
                break
            hits.append((idx, idx + len(header_lower), header_lower))
            start = idx + 1

    return hits


def _build_section_spans(
    hits: list[tuple[int, int, str]],
    text_length: int,
) -> list[tuple[int, int, str]]:
    """Build section spans from header hits.

    Each section spans from its header start to the next header start
    (or end of text).

    Args:
        hits: List of (start, end, header_name) from _extract_section_hits.
        text_length: Total length of the text.

    Returns:
        List of (section_start, section_end, section_name) tuples.
    """
    if not hits:
        return []

    # Sort by start position
    sorted_hits = sorted(hits, key=lambda x: x[0])

    sections = []
    for i, (start, _, name) in enumerate(sorted_hits):
        end = sorted_hits[i + 1][0] if i + 1 < len(sorted_hits) else text_length
        sections.append((start, end, name))

    return sections


def _get_section(
    offset: int,
    section_spans: list[tuple[int, int, str]],
) -> str | None:
    """Get the section name containing a given offset.

    Args:
        offset: Character offset in the text.
        section_spans: Section spans from _build_section_spans.

    Returns:
        Section name if offset is in a section, None otherwise.
    """
    for start, end, name in section_spans:
        if start <= offset < end:
            return name
    return None


def _header_overlap_fraction(
    span_start: int,
    span_end: int,
    header_hits: list[tuple[int, int, str]],
) -> float:
    """Calculate maximum overlap fraction between span and any header.

    Args:
        span_start: Span start offset.
        span_end: Span end offset.
        header_hits: Header hits from _extract_section_hits.

    Returns:
        Maximum overlap fraction (0.0 to 1.0).
    """
    span_len = span_end - span_start
    if span_len <= 0:
        return 0.0

    max_overlap = 0.0
    for h_start, h_end, _ in header_hits:
        overlap = max(0, min(span_end, h_end) - max(span_start, h_start))
        fraction = overlap / span_len
        max_overlap = max(max_overlap, fraction)

    return max_overlap


# =============================================================================
# SpanFilter Class
# =============================================================================


class SpanFilter:
    """Configurable filter for noisy span predictions.

    Filters are applied in order:
    1. Punctuation-only
    2. Anonymous patterns
    3. Stopwords
    4. Digits-only
    5. Lab value patterns
    6. Blacklist
    7. Header overlap
    8. Excluded sections

    Usage:
        >>> config = SpanFilterConfig(filter_stopwords=True)
        >>> filter = SpanFilter(config)
        >>> kept, dropped = filter.filter(spans, notes)
    """

    def __init__(self, config: SpanFilterConfig | None = None):
        """Initialize the filter with configuration.

        Args:
            config: Filter configuration. Uses defaults if None.
        """
        self.config = config or SpanFilterConfig()
        self._filters: list[tuple[str, Callable[[dict, str], bool]]] = []
        self._build_filters()

    def _build_filters(self) -> None:
        """Build the list of active filters based on config."""
        cfg = self.config

        # Anonymous check comes before punctuation since "___" is both
        if cfg.filter_anonymous:
            self._filters.append(("anonymous_pattern", lambda s, _: _is_anon(s.get("text", ""))))

        if cfg.filter_punctuation:
            self._filters.append(
                ("punctuation_only", lambda s, _: _is_punct_or_space(s.get("text", "")))
            )

        if cfg.filter_stopwords:
            self._filters.append(("stopword", lambda s, _: _is_stopword(s.get("text", ""))))

        if cfg.filter_digits_only:
            self._filters.append(("digits_only", lambda s, _: _is_digits_only(s.get("text", ""))))

        if cfg.filter_lab_values:
            self._filters.append(
                ("lab_value_pattern", lambda s, _: _is_lab_value_pattern(s.get("text", "")))
            )

        if cfg.blacklist:
            self._filters.append(
                (
                    "blacklisted",
                    lambda s, _, bl=cfg.blacklist: _is_blacklisted(s.get("text", ""), bl),
                )
            )

        # Check if span text IS a header label (exact match)
        if cfg.filter_headers:
            self._filters.append(
                (
                    "header_label",
                    lambda s, _, headers=cfg.section_headers: _is_header_label(
                        s.get("text", ""), headers
                    ),
                )
            )

    def filter_single(
        self,
        span: dict,
        note_text: str,
        header_hits: list[tuple[int, int, str]] | None = None,
        section_spans: list[tuple[int, int, str]] | None = None,
    ) -> tuple[bool, str | None]:
        """Check if a single span should be filtered.

        Args:
            span: Span dict with 'text', 'start', 'end' keys.
            note_text: Full text of the clinical note.
            header_hits: Pre-computed header hits (optional, for efficiency).
            section_spans: Pre-computed section spans (optional).

        Returns:
            Tuple of (keep, drop_reason). If keep is True, drop_reason is None.
        """
        cfg = self.config

        # Apply basic filters
        for reason, filter_fn in self._filters:
            if filter_fn(span, note_text):
                return False, reason

        # Header overlap check
        if cfg.filter_headers and header_hits:
            start = int(span.get("start", 0))
            end = int(span.get("end", 0))
            overlap = _header_overlap_fraction(start, end, header_hits)
            if overlap >= cfg.header_overlap_threshold:
                return False, "header_overlap"

        # Excluded section check
        if cfg.filter_excluded_sections and section_spans:
            start = int(span.get("start", 0))
            section = _get_section(start, section_spans)
            if section and section in cfg.excluded_sections:
                return False, f"excluded_section:{section}"

        return True, None

    def filter(
        self,
        spans: list[dict],
        notes: dict[str, str],
    ) -> tuple[list[dict], list[dict]]:
        """Filter spans, returning kept and dropped with reasons.

        Args:
            spans: List of span dicts with 'note_id', 'text', 'start', 'end'.
            notes: Dict mapping note_id to note text.

        Returns:
            Tuple of (kept_spans, dropped_spans).
            Dropped spans have 'drop_reason' key added.
        """
        cfg = self.config

        # Pre-compute header info per note
        note_header_hits: dict[str, list[tuple[int, int, str]]] = {}
        note_section_spans: dict[str, list[tuple[int, int, str]]] = {}

        if cfg.filter_headers or cfg.filter_excluded_sections:
            for note_id, text in notes.items():
                hits = _extract_section_hits(text, cfg.section_headers)
                note_header_hits[note_id] = hits
                note_section_spans[note_id] = _build_section_spans(hits, len(text))

        kept = []
        dropped = []

        for span in spans:
            note_id = str(span.get("note_id", ""))
            note_text = notes.get(note_id, "")
            header_hits = note_header_hits.get(note_id, [])
            section_spans = note_section_spans.get(note_id, [])

            keep, reason = self.filter_single(span, note_text, header_hits, section_spans)

            if keep:
                kept.append(span)
            else:
                dropped_span = span.copy()
                dropped_span["drop_reason"] = reason
                dropped.append(dropped_span)

        return kept, dropped
