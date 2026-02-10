import re
from typing import List, Tuple, Dict, Set, Optional

import numpy as np
import torch

from .types import GlinerPrediction
from .constants import DEFAULT_SECTION_HEADERS


# =============================================================================
# Text Normalization (for Aho-Corasick matching)
# =============================================================================


def normalize_whitespace(text: str) -> str:
    """Normalize all whitespace (newlines, tabs, multiple spaces) to single space."""
    return re.sub(r'\s+', ' ', text).strip()


def build_normalization_map(text: str) -> Tuple[str, List[int]]:
    """
    Normalize text and build a mapping from normalized positions back to original.

    Clinical notes often have embedded newlines/tabs that should match patterns
    with single spaces. This function collapses whitespace while tracking
    the original character positions.

    Args:
        text: Original text with arbitrary whitespace

    Returns:
        normalized_text: Text with whitespace normalized (multiple ws -> single space)
        position_map: List where position_map[norm_idx] = original_idx
    """
    normalized = []
    position_map = []

    i = 0
    prev_was_space = False

    while i < len(text):
        char = text[i]

        if char in ' \t\n\r':
            if not prev_was_space:
                normalized.append(' ')
                position_map.append(i)
                prev_was_space = True
        else:
            normalized.append(char)
            position_map.append(i)
            prev_was_space = False

        i += 1

    return ''.join(normalized), position_map


# =============================================================================
# Device Detection
# =============================================================================


def get_device() -> str:                                                                                                                                                                                                                                       
    if torch.cuda.is_available():                                                                                                                                                                                                                              
        return "cuda"                                                                                                                                                                                                                                          
    if torch.backends.mps.is_available():                                                                                                                                                                                                                      
        return "mps"
    return "cpu"

###################
#  GLINER UTILS  #
###################

def clean_mention_whitespace(mention: str) -> str:
    """Use regex + strip to clean up a mention from whitespace"""
    whitespace_pattern = re.compile(r"\s+")
    mention = mention.strip()
    mention = whitespace_pattern.sub(" ", mention)
    return mention

def align_offset_with_surface_form(text: str, start: int, end: int, trim_punctuation: bool = True) -> tuple:
    """
    - trims leading/trailing whitespace
    - (optionally) trims leading/trailing punctuation
    returns (start, end, raw_mention)
    """
    TRAIL_PUNCT = set(".,;:!?)]}>\"'")
    LEAD_PUNCT = set("([<{\"'")
    if start >= end:
        return start, end, ""

    # trim leading whitespace
    while start < end and text[start].isspace():
        start += 1

    # trim trailing whitespace
    while end > start and text[end - 1].isspace():
        end -= 1

    if trim_punctuation:
        while start < end and text[start] in LEAD_PUNCT:
            start += 1
            while start < end and text[start].isspace():
                start += 1

        # trim trailing punct
        while end > start and text[end - 1] in TRAIL_PUNCT:
            end -= 1
            while end > start and text[end - 1].isspace():
                end -= 1

    return start, end, text[start:end]

def prune_overlapping_spans(predictions: List[GlinerPrediction]) -> List[GlinerPrediction]:
    """
    Greedy non-overlap pruning: longest span wins.
    Ties broken by earlier start position.
    """
    # Sort by length (longest first), then start position
    predictions = sorted(predictions, key=lambda prediction: (-(prediction.end - prediction.start), prediction.start))

    chosen = []
    kept_intervals = []
    for prediction in predictions:
        if prediction.end <= prediction.start:
            continue

        # Check overlap with already kept intervals
        overlaps = any(prediction.start < ke and ks < prediction.end for ks, ke in kept_intervals)
        if not overlaps:
            chosen.append(prediction)
            kept_intervals.append((prediction.start, prediction.end))

    chosen.sort(key=lambda prediction: (prediction.start, prediction.end))
    return chosen

def chunk_text(text: str, max_chars: int = 8000, overlap: int = 800) -> List[tuple]:
    """
    Returns list of (chunk_start, chunk_end, chunk_text).
    Choose max_chars so GLiNER doesn't truncate internally.
    """
    text_length = len(text)
    chunks = []
    step = max_chars - overlap
    start = 0
    while start < text_length:
        end = min(start + max_chars, text_length)
        chunks.append((start, end, text[start:end]))
        if end == text_length:
            break
        start += step
    return chunks


def tokenize_with_offsets(text: str) -> Tuple[List[str], List[Tuple[int, int]]]:
    """
    Whitespace tokenization preserving exact [start,end) char offsets for each token.
    Handles multiple spaces, tabs, and newlines correctly.
    """
    tokens: List[str] = []
    offsets: List[Tuple[int, int]] = []
    position = 0
    text_length = len(text)

    while position < text_length:
        while position < text_length and text[position].isspace():
            position += 1
        if position >= text_length:
            break

        start = position
        while position < text_length and not text[position].isspace():
            position += 1
        end = position

        tokens.append(text[start:end])
        offsets.append((start, end))

    return tokens, offsets

def trim_span_whitespace(text: str, start: int, end: int) -> Tuple[int, int]:
    """Trim leading/trailing whitespace inside [start,end) span."""
    text_length = len(text)
    start = max(0, min(int(start), text_length))
    end = max(0, min(int(end), text_length))
    if start >= end:
        return start, start

    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1

    return start, end

def char_span_to_token_span_overlap(
    char_start: int,
    char_end: int,
    offsets: List[Tuple[int, int]],
) -> Tuple[int | None, int | None]:
    """
    Map [char_start,char_end) to token indices [start_token,end_token] (inclusive end)
    by ANY overlap with token spans (robust, but can slightly over-extend).
    """
    start_token = None
    end_token = None

    for token_index, (token_start, token_end) in enumerate(offsets):
        if char_start < token_end and char_end > token_start:  # overlap
            if start_token is None:
                start_token = token_index
            end_token = token_index

    return start_token, end_token

def char_span_to_token_span_strict(
    char_start: int,
    char_end: int,
    offsets: List[Tuple[int, int]],
) -> Tuple[int | None, int | None]:
    """
    Stricter mapping: start/end by overlap, but require interior tokens to be fully contained.
    This can drop more spans but reduces over-extension.
    """
    start_token, end_token = char_span_to_token_span_overlap(char_start, char_end, offsets)
    if start_token is None or end_token is None:
        return None, None

    for token_index in range(start_token + 1, end_token):
        token_start, token_end = offsets[token_index]
        if not (token_start >= char_start and token_end <= char_end):
            return None, None

    return start_token, end_token

def chunk_tokens_with_overlap(
    tokens: List[str],
    ner_spans: List[List],
    max_tokens: int = 512,
    stride: int = 128,
) -> List[Dict]:
    """
    Split long token sequences into overlapping windows and remap token-level ner spans.

    tokens: full token list
    ner_spans: list of [start_token, end_token, label] in full-token indices
    max_tokens: window size
    stride: overlap size (step = max_tokens - stride)

    Returns list of {"tokenized_text": window_tokens, "ner": window_spans}
    """
    assert 0 <= stride < max_tokens, "stride must be in [0, max_tokens)"
    chunks: List[Dict] = []

    token_count = len(tokens)
    step = max_tokens - stride
    start = 0

    while start < token_count:
        end = min(start + max_tokens, token_count)
        window_tokens = tokens[start:end]

        window_spans: List[List] = []
        for span_start, span_end, label in ner_spans:
            # span completely outside this window
            if span_end < start or span_start >= end:
                continue

            # clamp span to window and remap to window-relative indices
            window_span_start = max(span_start, start) - start
            window_span_end = min(span_end, end - 1) - start
            if window_span_start <= window_span_end:
                window_spans.append([window_span_start, window_span_end, label])

        # keep only windows that have at least one entity
        if window_spans:
            chunks.append({"tokenized_text": window_tokens, "ner": window_spans})

        if end == token_count:
            break
        start += step

    return chunks


# =============================================================================
# Stage 2: Context and Section Utilities
# =============================================================================


def norm_optional(x) -> Optional[str]:
    """
    Normalize a value to a string, returning None for empty/null-like values.

    Handles various "null-like" values from pandas DataFrames and SNOMED data:
    - None
    - NaN (float)
    - Empty strings
    - String representations of null ("nan", "none", "null")

    Args:
        x: Any value to normalize

    Returns:
        Stripped string, or None if the value is null-like
    """
    if x is None:
        return None
    try:
        if isinstance(x, float) and np.isnan(x):
            return None
    except (TypeError, ValueError):
        pass
    s = str(x).strip()
    if s == "" or s.lower() in {"nan", "none", "null"}:
        return None
    return s


def clean_mention(text: str) -> Optional[str]:
    """
    Clean and validate a mention text.

    Normalizes whitespace and filters by length (2-200 characters).
    Returns None for invalid mentions.

    Args:
        text: Raw mention text

    Returns:
        Cleaned mention, or None if invalid
    """
    if text is None:
        return None
    s = str(text)
    s = re.sub(r"\s+", " ", s).strip()
    if not s or len(s) < 2 or len(s) > 200:
        return None
    return s


def extract_context_window(
    text: str,
    start: int,
    end: int,
    window_words: int = 10,
) -> Tuple[str, str, str]:
    """
    Extract context window around a mention span.

    Splits text into left context, mention, and right context based on
    word boundaries. Used for KRISSBERT encoding with surrounding context.

    Args:
        text: Full text containing the mention
        start: Start character offset of mention
        end: End character offset of mention
        window_words: Number of words to include on each side

    Returns:
        Tuple of (left_context, mention, right_context)
        Returns ("", "", "") if bounds are invalid

    Example:
        >>> text = "The patient has chest pain and shortness of breath."
        >>> extract_context_window(text, 16, 26, window_words=3)
        ('patient has', 'chest pain', 'and shortness of')
    """
    if not text or start < 0 or end > len(text):
        return "", "", ""

    mention = text[start:end]

    left_text = text[:start]
    left_words = left_text.split()
    left_context = " ".join(left_words[-window_words:]) if left_words else ""

    right_text = text[end:]
    right_words = right_text.split()
    right_context = " ".join(right_words[:window_words]) if right_words else ""

    return left_context, mention, right_context


def extract_sections(
    text: str,
    section_headers: List[str] | None = None,
) -> Dict[str, Tuple[int, int]]:
    """
    Extract section boundaries from clinical note text.

    Finds all occurrences of section headers and computes the span
    (start, end) for each section. Each section extends from its header
    to the start of the next header (or end of text).

    Args:
        text: Full clinical note text
        section_headers: List of section header strings to find.
            Defaults to DEFAULT_SECTION_HEADERS if None.

    Returns:
        Dict mapping section name to (start, end) tuple.
        Section names are normalized to match the canonical header.

    Example:
        >>> text = "Chief Complaint: chest pain\\nHistory of Present Illness: ..."
        >>> sections = extract_sections(text)
        >>> sections["Chief Complaint:"]
        (0, 27)
    """
    if not text:
        return {}

    if section_headers is None:
        section_headers = DEFAULT_SECTION_HEADERS

    escaped_headings = [re.escape(h) for h in section_headers]
    pattern = r"(" + "|".join(escaped_headings) + r")"

    sections = {}
    matches = list(re.finditer(pattern, text, re.IGNORECASE))

    for i, match in enumerate(matches):
        section_name = match.group(1)
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)

        # Normalize section name to canonical form
        for heading in section_headers:
            if heading.lower() == section_name.lower():
                section_name = heading
                break

        sections[section_name] = (start, end)

    return sections


def get_section_for_span(
    sections: Dict[str, Tuple[int, int]],
    start: int,
    end: int,
) -> Optional[str]:
    """
    Return the section name containing a span.

    Checks if the span [start, end) is fully contained within any section.

    Args:
        sections: Section boundaries from extract_sections()
        start: Start character offset of span
        end: End character offset of span

    Returns:
        Section name if span is contained in a section, None otherwise
    """
    for section_name, (sec_start, sec_end) in sections.items():
        if start >= sec_start and end <= sec_end:
            return section_name
    return None

