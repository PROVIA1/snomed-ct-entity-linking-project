#!/usr/bin/env python3
"""
Span cleaning and deduplication pipeline.

Steps:
1) Remove exact duplicates (same note_id, start, end)
2) Drop section header labels
3) Drop spans overlapping section headers
4) Drop spans in excluded sections (medication lists)
5) Drop punctuation-only and anonymization artifacts
6) Drop stopwords and digit-only mentions
7) Apply blacklist filtering (from JSON file)
8) Deduplicate overlapping spans using "longest wins" strategy

Outputs:
- out_kept: Cleaned spans
- out_dropped: Dropped spans with reasons
"""

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Set

import pandas as pd

try:
    from nltk.corpus import stopwords
    STOPWORDS = set(stopwords.words("english"))
except Exception as e:
    raise ImportError(
        "NLTK required. Install: pip install nltk\n"
        "Then: python -c \"import nltk; nltk.download('stopwords')\""
    ) from e


# Section headers to detect in clinical notes
SECTION_HEADERS = [
    "past medical history:", "allergies:", "history of present illness:",
    "physical exam:", "admission date:", "discharge date:", "attending:",
    "major surgical or invasive procedure:", "family history:",
    "discharge disposition:", "discharge condition:", "discharge instructions:",
    "name:", "unit no:", "social history:", "chief complaint:",
    "pertinent results:", "discharge medications:", "medications on admission:",
    "___ on admission:", "discharge diagnosis:", "followup instructions:",
    "brief hospital course:", "facility:", "impression:",
]

# Sections to exclude (medication lists produce many false positives)
EXCLUDE_SECTIONS = {
    "medications on admission:",
    "___ on admission:",
    "discharge medications:",
}

# Threshold for header overlap detection
HEADER_OVERLAP_THRESHOLD = 0.80

# Blacklist loaded from JSON at runtime
_BLACKLIST: Optional[Set[str]] = None


def load_blacklist(json_path: str) -> Set[str]:
    """Load blacklist terms from JSON file."""
    with open(json_path, 'r') as f:
        data = json.load(f)
    if isinstance(data, list):
        return set(term.lower().strip() for term in data)
    elif isinstance(data, dict) and 'blacklist' in data:
        return set(term.lower().strip() for term in data['blacklist'])
    else:
        raise ValueError("Invalid blacklist format. Expected list or dict with 'blacklist' key.")


def normalize(s: str) -> str:
    """Normalize whitespace and lowercase."""
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def is_punct_or_space(s: str) -> bool:
    """Check if string is only punctuation/whitespace."""
    s = (s or "").strip()
    return not s or re.fullmatch(r"[\W_]+", s) is not None


def is_anon(s: str) -> bool:
    """Check if string is an anonymization marker (e.g., ___)."""
    s = (s or "").strip()
    return "___" in s or re.fullmatch(r"_+", s) is not None


def is_stopword(s: str) -> bool:
    """Check if string is a stopword (alphabetic only)."""
    t = (s or "").strip().lower()
    if not t or re.fullmatch(r"[a-z]+", t) is None:
        return False
    return t in STOPWORDS


def is_digits_only(s: str) -> bool:
    """Check if string is only digits."""
    return re.fullmatch(r"\d+", (s or "").strip()) is not None


def is_blacklisted(s: str) -> bool:
    """Check if string is in the blacklist."""
    if _BLACKLIST is None:
        return False
    return (s or "").strip().lower() in _BLACKLIST


def is_lab_value_pattern(s: str) -> bool:
    """Check if string matches lab value patterns (e.g., Na-139, baso-0)."""
    t = (s or "").strip().lower()
    # word-number pattern
    if re.fullmatch(r"[a-z]{2,10}-\d+\.?\d*", t):
        return True
    # word-word-number pattern
    if re.fullmatch(r"[a-z]{1,6}-[a-z]{1,6}-\d+\.?\d*", t):
        return True
    return False


# Patterns for span refinement
LAB_VALUE_SUFFIX_PATTERN = re.compile(r'^(.+?)\s*[-:]\s*\d+\.?\d*\s*[*#]?\s*$')
TRAILING_PUNCT_PATTERN = re.compile(r'[:;,.\s]+$')


def refine_span_boundaries(text: str, start: int, end: int) -> Tuple[int, int, bool]:
    """
    Refine span boundaries by trimming lab value suffixes and trailing punctuation.

    Examples:
        'HCO3-22' → 'HCO3' (trim lab suffix)
        'Ext:' → 'Ext' (trim trailing punct)

    Returns:
        (new_start, new_end, was_refined)
    """
    if start < 0 or end > len(text) or start >= end:
        return start, end, False

    mention = text[start:end]
    original_end = end

    # 1. Trim trailing lab values: "HCO3-22" → "HCO3"
    match = LAB_VALUE_SUFFIX_PATTERN.match(mention)
    if match:
        trimmed = match.group(1).strip()
        end = start + len(trimmed)
        mention = trimmed

    # 2. Trim trailing punctuation: "Ext:" → "Ext"
    trimmed = TRAILING_PUNCT_PATTERN.sub('', mention)
    if len(trimmed) < len(mention):
        end = start + len(trimmed)

    was_refined = (end != original_end)
    return start, end, was_refined


def build_section_regex():
    """Build regex pattern for section header detection."""
    def header_to_pattern(h: str) -> str:
        esc = re.escape(h.strip())
        return esc.replace(r"\ ", r"\s+")

    pattern = r"^\s*(?P<header>(" + "|".join(header_to_pattern(h) for h in SECTION_HEADERS) + r"))"
    return re.compile(pattern, re.IGNORECASE | re.MULTILINE)


SECTION_REGEX = build_section_regex()
HEADER_SET = {normalize(h).rstrip(":") for h in SECTION_HEADERS}
EXCLUDE_SECTIONS_NORM = {normalize(s) for s in EXCLUDE_SECTIONS}


def is_header_label(text: str) -> bool:
    """Check if text matches a section header."""
    t = normalize(text).rstrip(":")
    return t in HEADER_SET


def extract_section_hits(note_text: str) -> List[Tuple[int, int, str]]:
    """Find all section header positions in note text."""
    hits = []
    for m in SECTION_REGEX.finditer(note_text):
        header = re.sub(r"\s+", " ", m.group("header").strip())
        hits.append((m.start(), m.end(), header))
    return sorted(hits, key=lambda x: x[0])


def build_section_spans(note_text: str, hits: List[Tuple[int, int, str]]) -> List[Tuple[int, int, str]]:
    """Build section spans from header positions."""
    spans = []
    for i, (start, _, name) in enumerate(hits):
        end = hits[i + 1][0] if i + 1 < len(hits) else len(note_text)
        spans.append((start, end, name))
    return spans


def get_section(section_spans: List[Tuple[int, int, str]], offset: int) -> str:
    """Get section name for a character offset."""
    for start, end, name in section_spans:
        if start <= offset < end:
            return name
    return "UNKNOWN"


def header_overlap_fraction(hits: List[Tuple[int, int, str]], start: int, end: int) -> float:
    """Calculate fraction of span that overlaps with a header."""
    span_len = max(0, end - start)
    if span_len == 0:
        return 0.0
    max_overlap = 0
    for hs, he, _ in hits:
        overlap = max(0, min(end, he) - max(start, hs))
        max_overlap = max(max_overlap, overlap)
    return max_overlap / span_len


def pick_col(df: pd.DataFrame, preferred: List[str]) -> str:
    """Find first matching column name from preferred list."""
    for c in preferred:
        if c in df.columns:
            return c
    raise ValueError(f"Missing column. Tried: {preferred}. Found: {list(df.columns)}")


def dedup_longest_wins(df: pd.DataFrame, note_col: str, start_col: str, end_col: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Deduplicate overlapping spans - longest span wins.
    Returns (kept_df, dropped_df).
    """
    if df.empty:
        return df, pd.DataFrame()

    kept_rows = []
    dropped_rows = []

    for _, group in df.groupby(note_col):
        spans = group.to_dict("records")
        # Sort by length descending, then start position
        spans.sort(key=lambda x: (-(int(x[end_col]) - int(x[start_col])), int(x[start_col])))

        kept_intervals = []
        for span in spans:
            s, e = int(span[start_col]), int(span[end_col])

            # Check overlap with kept spans
            overlaps = any(s < ke and ks < e for ks, ke in kept_intervals)

            if overlaps:
                span["drop_reason"] = "DEDUP_OVERLAP"
                dropped_rows.append(span)
            else:
                kept_rows.append(span)
                kept_intervals.append((s, e))

    kept_df = pd.DataFrame(kept_rows)
    dropped_df = pd.DataFrame(dropped_rows)

    if not kept_df.empty:
        kept_df = kept_df.sort_values([note_col, start_col]).reset_index(drop=True)

    return kept_df, dropped_df


def main():
    ap = argparse.ArgumentParser(description="Clean and deduplicate span predictions")
    ap.add_argument("--pred", required=True, help="Predictions CSV")
    ap.add_argument("--notes", required=True, help="Notes CSV")
    ap.add_argument("--out_kept", required=True, help="Output CSV for kept spans")
    ap.add_argument("--out_dropped", required=True, help="Output CSV for dropped spans")
    ap.add_argument("--blacklist_json", type=str, help="Blacklist JSON file")
    args = ap.parse_args()

    # Load blacklist
    global _BLACKLIST
    if args.blacklist_json:
        _BLACKLIST = load_blacklist(args.blacklist_json)
        print(f"Loaded {len(_BLACKLIST)} blacklist terms")

    preds = pd.read_csv(args.pred)
    notes = pd.read_csv(args.notes)

    # Step 1: Remove exact duplicates
    initial_count = len(preds)
    preds = preds.drop_duplicates(subset=["note_id", "start", "end"])
    exact_dups = initial_count - len(preds)

    # Get column names
    note_col = pick_col(preds, ["note_id"])
    start_col = pick_col(preds, ["start", "begin"])
    end_col = pick_col(preds, ["end", "stop"])
    mention_col = pick_col(preds, ["mention", "text"])

    # Build note text lookup
    note_text_col = pick_col(notes, ["text"])
    note_map = dict(zip(notes[pick_col(notes, ["note_id"])].astype(str), notes[note_text_col]))

    original_cols = list(preds.columns)
    kept_rows = []
    dropped_rows = []

    # Cache for section info per note
    section_cache: Dict[str, Tuple[List, List]] = {}

    def make_row(row: pd.Series, drop_reason: str = None,
                 refined_start: int = None, refined_end: int = None,
                 refined_mention: str = None) -> Dict:
        d = {c: row[c] for c in original_cols}
        # Apply refined values if provided
        if refined_start is not None:
            d[start_col] = refined_start
        if refined_end is not None:
            d[end_col] = refined_end
        if refined_mention is not None:
            d[mention_col] = refined_mention
        if drop_reason:
            d["drop_reason"] = drop_reason
        return d

    for _, row in preds.iterrows():
        try:
            nid = str(row[note_col])
            start = int(row[start_col])
            end = int(row[end_col])
        except Exception:
            continue

        note_text = note_map.get(nid)
        if not isinstance(note_text, str):
            continue

        # Step 2: Refine span boundaries (trim lab suffixes, trailing punct)
        start, end, was_refined = refine_span_boundaries(note_text, start, end)

        # Update mention after refinement
        mention = note_text[start:end] if was_refined else (
            "" if pd.isna(row[mention_col]) else str(row[mention_col])
        )

        # Get section info (cached)
        if nid not in section_cache:
            hits = extract_section_hits(note_text)
            spans = build_section_spans(note_text, hits)
            section_cache[nid] = (hits, spans)
        hits, spans = section_cache[nid]
        section = normalize(get_section(spans, start))

        # Apply filters
        if is_header_label(mention):
            dropped_rows.append(make_row(row, "HEADER_LABEL", start, end, mention))
            continue

        if header_overlap_fraction(hits, start, end) >= HEADER_OVERLAP_THRESHOLD:
            dropped_rows.append(make_row(row, "HEADER_OVERLAP", start, end, mention))
            continue

        if section in EXCLUDE_SECTIONS_NORM:
            dropped_rows.append(make_row(row, "EXCLUDED_SECTION", start, end, mention))
            continue

        if is_punct_or_space(mention):
            dropped_rows.append(make_row(row, "PUNCT_OR_SPACE", start, end, mention))
            continue

        if is_anon(mention):
            dropped_rows.append(make_row(row, "ANON", start, end, mention))
            continue

        if is_stopword(mention):
            dropped_rows.append(make_row(row, "STOPWORD", start, end, mention))
            continue

        if is_digits_only(mention):
            dropped_rows.append(make_row(row, "DIGITS_ONLY", start, end, mention))
            continue

        if is_blacklisted(mention):
            dropped_rows.append(make_row(row, "BLACKLIST", start, end, mention))
            continue

        if is_lab_value_pattern(mention):
            dropped_rows.append(make_row(row, "LAB_VALUE", start, end, mention))
            continue

        kept_rows.append(make_row(row, refined_start=start, refined_end=end, refined_mention=mention))

    kept_df = pd.DataFrame(kept_rows)
    dropped_df = pd.DataFrame(dropped_rows)

    # Step 8: Dedup overlapping spans
    pre_dedup = len(kept_df)
    if not kept_df.empty:
        kept_df, dedup_dropped = dedup_longest_wins(kept_df, note_col, start_col, end_col)
        if not dedup_dropped.empty:
            dropped_df = pd.concat([dropped_df, dedup_dropped], ignore_index=True)
    overlap_dedup = pre_dedup - len(kept_df)

    # Ensure correct columns
    kept_cols = original_cols
    dropped_cols = original_cols + ["drop_reason"]

    if kept_df.empty:
        kept_df = pd.DataFrame(columns=kept_cols)
    else:
        kept_df = kept_df.reindex(columns=kept_cols)

    if dropped_df.empty:
        dropped_df = pd.DataFrame(columns=dropped_cols)
    else:
        dropped_df = dropped_df.reindex(columns=dropped_cols)

    kept_df.to_csv(args.out_kept, index=False)
    dropped_df.to_csv(args.out_dropped, index=False)

    # Print summary
    print(f"\nTotal input: {initial_count:,}")
    print(f"Exact duplicates removed: {exact_dups:,}")
    print(f"Kept: {len(kept_df):,} ({len(kept_df)/max(1,initial_count):.1%})")
    print(f"Dropped: {len(dropped_df):,}")
    print(f"  (Overlap dedup: {overlap_dedup:,})")

    if not dropped_df.empty:
        print("\nDrop reasons:")
        print(dropped_df["drop_reason"].value_counts().to_string())


if __name__ == "__main__":
    main()
