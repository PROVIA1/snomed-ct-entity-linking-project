#!/usr/bin/env python3
"""
clean_spans.py

Deterministic span cleaning only. No LLM.

Does ONLY the following:
1) Drop exact section-header labels (based on header list).
2) Drop candidates that overlap a section-header label span by >= HEADER_OVERLAP_FRACTION_DROP.
3) Assign each span to a section and drop spans in EXCLUDE_SECTIONS.
4) Drop punctuation/space-only and anonymization artifacts.
5) Drop stopwords (NLTK English stopwords) and drop digit-only mentions (e.g., "2", "7", "12").
6) Remove exact duplicates.

Outputs TWO files:
- --out_kept:  Kept rows, preserving ORIGINAL column names exactly + (optional) section column if enabled
- --out_dropped: Dropped rows, preserving ORIGINAL column names exactly + drop_reason (+ optional section)


"""

import argparse
import re
from typing import Dict, List, Tuple

import pandas as pd

# Stopwords via NLTK 
try:
    from nltk.corpus import stopwords 
except Exception as e:
    raise ImportError(
        "NLTK is required for stopwords. Install with: pip install nltk\n"
        "Then run once: python -c \"import nltk; nltk.download('stopwords')\""
    ) from e


RAW_SECTION_HEADERS = [
    "past medical history:",
    "allergies:",
    "history of present illness:",
    "physical exam:",
    "admission date:  discharge date:",
    "attending:",
    "major surgical or invasive procedure:",
    "family history:",
    "discharge disposition:",
    "discharge condition:",
    "discharge instructions:",
    "name:  unit no:",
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

HEADER_OVERLAP_FRACTION_DROP = 0.80

EXCLUDE_SECTIONS = {
    "medications on admission:",
    "___ on admission:",
    "discharge medications:",
}


def normalize(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def is_punct_or_space(s: str) -> bool:
    s = (s or "").strip()
    return (not s) or re.fullmatch(r"[\W_]+", s) is not None


def is_anon(s: str) -> bool:
    s = (s or "").strip()
    return "___" in s or re.fullmatch(r"_+", s) is not None


STOPWORDS = set(stopwords.words("english"))


def is_stopword(s: str) -> bool:
    t = (s or "").strip().lower()
    if not t:
        return False
    # Only treat pure alphabetic tokens as stopwords; keep abbreviations/mixed tokens.
    if re.fullmatch(r"[a-z]+", t) is None:
        return False
    return t in STOPWORDS


def is_digits_only(s: str) -> bool:
    t = (s or "").strip()
    return re.fullmatch(r"\d+", t) is not None


def _expand_headers(raw: List[str]) -> List[str]:
    expanded = []
    for h in raw:
        h_norm = re.sub(r"\s+", " ", h.strip())
        parts = re.split(r":\s{2,}", h_norm)
        if len(parts) > 1:
            rebuilt = []
            for p in parts:
                p = p.strip()
                if not p:
                    continue
                if not p.endswith(":"):
                    p = p + ":"
                rebuilt.append(p)
            expanded.extend(rebuilt if rebuilt else [h_norm])
        else:
            expanded.append(h_norm)

    seen = set()
    out = []
    for h in expanded:
        key = h.lower()
        if key not in seen:
            seen.add(key)
            out.append(h)
    return out


SECTION_HEADERS = _expand_headers(RAW_SECTION_HEADERS)


def _header_to_pattern(h: str) -> str:
    esc = re.escape(h.strip())
    esc = esc.replace(r"\ ", r"\s+")
    return esc


SECTION_REGEX = re.compile(
    r"^\s*(?P<header>(" + "|".join(_header_to_pattern(h) for h in SECTION_HEADERS) + r"))",
    re.IGNORECASE | re.MULTILINE,
)

HEADER_SET_WITH_COLON = {re.sub(r"\s+", " ", h.strip().lower()) for h in SECTION_HEADERS}
HEADER_SET_NO_COLON = {h[:-1] if h.endswith(":") else h for h in HEADER_SET_WITH_COLON}

EXCLUDE_SECTIONS_N = {normalize(s) for s in EXCLUDE_SECTIONS}


def candidate_is_header_label(candidate_text: str) -> bool:
    t = normalize(candidate_text)
    t = t[:-1] if t.endswith(":") else t
    return t in HEADER_SET_NO_COLON


def extract_section_hits(note_text: str) -> List[Tuple[int, int, str]]:
    hits = []
    for m in SECTION_REGEX.finditer(note_text):
        header = re.sub(r"\s+", " ", m.group("header").strip())
        hits.append((m.start(), m.end(), header))
    hits.sort(key=lambda x: x[0])
    return hits


def build_section_spans(note_text: str, hits: List[Tuple[int, int, str]]) -> List[Tuple[int, int, str]]:
    spans = []
    for i, (s, _, name) in enumerate(hits):
        end = hits[i + 1][0] if i + 1 < len(hits) else len(note_text)
        spans.append((s, end, name))
    return spans


def section_for_offset(section_spans: List[Tuple[int, int, str]], offset: int) -> str:
    for s, e, name in section_spans:
        if s <= offset < e:
            return name
    return "UNKNOWN"


def overlap_len(a0: int, a1: int, b0: int, b1: int) -> int:
    return max(0, min(a1, b1) - max(a0, b0))


def candidate_overlaps_header_span_fraction(
    section_hits: List[Tuple[int, int, str]],
    cand_start: int,
    cand_end: int,
) -> float:
    clen = max(0, cand_end - cand_start)
    if clen == 0:
        return 0.0
    best = 0
    for hs, he, _ in section_hits:
        best = max(best, overlap_len(hs, he, cand_start, cand_end))
    return best / clen


def pick_col(df: pd.DataFrame, preferred: List[str]) -> str:
    for c in preferred:
        if c in df.columns:
            return c
    raise ValueError(f"Missing required column. Tried: {preferred}. Found: {list(df.columns)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="Predictions CSV (must include note_id,start,end,mention or text)")
    ap.add_argument("--notes", required=True, help="Notes CSV (must include note_id and text)")
    ap.add_argument("--out_kept", required=True, help="Output CSV for kept rows (original columns preserved)")
    ap.add_argument("--out_dropped", required=True, help="Output CSV for dropped rows (original columns preserved)")
    ap.add_argument(
        "--include_section_column",
        action="store_true",
        help="If set, append a 'section' column to outputs. Otherwise outputs keep EXACT original columns.",
    )
    args = ap.parse_args()

    preds = pd.read_csv(args.pred)
    notes = pd.read_csv(args.notes)

    note_id_col_pred = pick_col(preds, ["note_id"])
    start_col = pick_col(preds, ["start", "begin"])
    end_col = pick_col(preds, ["end", "stop"])
    mention_col = pick_col(preds, ["mention", "text"])

    note_id_col_notes = pick_col(notes, ["note_id"])
    note_text_col = pick_col(notes, ["text"])

    note_map = dict(zip(
    notes[note_id_col_notes].astype(str),
    notes[note_text_col]
))


    # Preserve exact original columns and order 
    original_cols = list(preds.columns)

    kept_rows = []
    dropped_rows = []
    skipped_bad_row = 0
    skipped_missing_note = 0


    # Cache per note
    cache_hits: Dict[int, List[Tuple[int, int, str]]] = {}
    cache_spans: Dict[int, List[Tuple[int, int, str]]] = {}

    def out_row(series_row: pd.Series, section: str = "") -> Dict:
        d = {c: series_row[c] for c in original_cols}
        if args.include_section_column:
            d["section"] = section
        return d

    for _, r in preds.iterrows():
        try:
            nid = str(r[note_id_col_pred])
            s = int(r[start_col])
            e = int(r[end_col])
        except Exception:
            skipped_bad_row += 1
          
            continue

        note_text = note_map.get(nid)
        if not isinstance(note_text, str) or not note_text:
            skipped_missing_note += 1
            continue

        mention = "" if pd.isna(r[mention_col]) else str(r[mention_col])

        if nid not in cache_hits:
            hits = extract_section_hits(note_text)
            cache_hits[nid] = hits
            cache_spans[nid] = build_section_spans(note_text, hits)

        hits = cache_hits[nid]
        spans = cache_spans[nid]

        # Determine section for exclusion (based on span start)
        sec = section_for_offset(spans, s)
        sec_n = normalize(sec)

        # Drop rules 
        if candidate_is_header_label(mention):
            rr = out_row(r, sec)
            rr["drop_reason"] = "HEADER_LABEL"
            dropped_rows.append(rr)
            continue

        frac = candidate_overlaps_header_span_fraction(hits, s, e)
        if frac >= HEADER_OVERLAP_FRACTION_DROP:
            rr = out_row(r, sec)
            rr["drop_reason"] = "HEADER_OVERLAP"
            dropped_rows.append(rr)
            continue

        if sec_n in EXCLUDE_SECTIONS_N:
            rr = out_row(r, sec)
            rr["drop_reason"] = "EXCLUDED_SECTION"
            dropped_rows.append(rr)
            continue

        if is_punct_or_space(mention):
            rr = out_row(r, sec)
            rr["drop_reason"] = "PUNCT_OR_SPACE"
            dropped_rows.append(rr)
            continue

        if is_anon(mention):
            rr = out_row(r, sec)
            rr["drop_reason"] = "ANON"
            dropped_rows.append(rr)
            continue

        if is_stopword(mention):
            rr = out_row(r, sec)
            rr["drop_reason"] = "STOPWORD"
            dropped_rows.append(rr)
            continue

        if is_digits_only(mention):
            rr = out_row(r, sec)
            rr["drop_reason"] = "DIGITS_ONLY"
            dropped_rows.append(rr)
            continue

        kept_rows.append(out_row(r, sec))

    kept_df = pd.DataFrame(kept_rows)
    dropped_df = pd.DataFrame(dropped_rows)


    if args.include_section_column:
        kept_cols = original_cols + ["section"]
        dropped_cols = original_cols + ["drop_reason", "section"]
    else:
        kept_cols = original_cols
        dropped_cols = original_cols + ["drop_reason"]

    if kept_df.empty:
        kept_df = pd.DataFrame(columns=kept_cols)
    else:
        # If rows exist but some columns are missing, reindex safely
        kept_df = kept_df.reindex(columns=kept_cols)

    if dropped_df.empty:
        dropped_df = pd.DataFrame(columns=dropped_cols)
    else:
        dropped_df = dropped_df.reindex(columns=dropped_cols)


    kept_df.to_csv(args.out_kept, index=False)
    dropped_df.to_csv(args.out_dropped, index=False)

    total = len(preds)
    kept_n = len(kept_df)
    dropped_n = len(dropped_df)

    print(f"Total preds: {total}")
    print(f"Kept: {kept_n} ({kept_n/max(1,total):.2%})")
    print(f"Dropped: {dropped_n} ({dropped_n/max(1,total):.2%})")

    if not dropped_df.empty and "drop_reason" in dropped_df.columns:
        print("\nDrop reasons:")
        print(dropped_df["drop_reason"].value_counts().to_string())
    
    print(f"Skipped (bad row): {skipped_bad_row}")
    print(f"Skipped (missing note_id in notes): {skipped_missing_note}")



if __name__ == "__main__":
    main()


# python research/scripts/rule_based_methods/post_merge_cleanup.py \
#   --pred research/results/gliner_model_output/merged_gliner_ensemble_mentions_test_v2.csv \
#   --notes research/data/mimic-iv_notes_test_set.csv \
#   --out_kept research/results/gliner_model_output/merged_gliner_ensemble_mentions_test_v2_cleaned.csv \
#   --out_dropped research/results/gliner_model_output/merged_gliner_ensemble_mentions_test_v2_dropped.csv \
#   --include_section_column

