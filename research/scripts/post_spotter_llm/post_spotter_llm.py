#!/usr/bin/env python3
"""
post_spotter_llm.py

LLM post-spotter adjudication (DROP/KEEP/TRIM/SPLIT) with:
- section headers EXACTLY from user-provided list (no invented headers)
- absolute sentence offsets (no .find() bug)
- TRIM/SPLIT return offsets relative to sentence, mapped back to note
- JSON enforced via response_format JSON Schema when available, with retry fallback
- candidate text vs note substring mismatch handling
- sentence-level batching
- validation that returned offsets align with returned text (repairs / safe fallbacks)
- decision/spans consistency (DROP => spans = [])
- clamp candidate rel offsets before sending to LLM
- safer header-overlap dropping using overlap fraction threshold
"""

import argparse
import json
import re
from collections import defaultdict
from typing import Dict, List, Tuple

import pandas as pd
from openai import OpenAI

MODEL = "gpt-5.2"
TEMPERATURE = 0.0
MAX_RETRIES = 2
SENT_WINDOW = 450
VALIDATION_MODE = "repair_text"
HEADER_OVERLAP_FRACTION_DROP = 0.80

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

SYSTEM_PROMPT = """
You are a medical practitioner tasked with classifying a discharge note for a patient.
You must evaluate candidate terms detected by another system.

You are given:
- ONE sentence from a hospital discharge note
- the section header name (from a fixed list)
- multiple candidate terms within the sentence with character offsets (relative to the sentence)

Instructions:
- '___' are anonymized parts of the note. Ignore them.
- The candidate terms are already detected. Do NOT find new terms.
- Section titles are NOT annotatable terms; if a candidate is a section title, DROP it.

Categories of valid annotatable terms:
- Medical Conditions and Disorders:
  Includes general and specific health conditions, such as heart function, respiratory rate,
  mental status, kidney function, inflammation, and various system-specific conditions.
- Diagnosis and Clinical Findings:
  Encompasses aspects of patient assessment, like discomfort, body temperature, mortality,
  vital signs, and functional status.
- Treatment and Management:
  Covers treatments including rehabilitation guidelines, pain management, surgical procedures,
  fluid and electrolyte replacement, nutritional regimens, and medication management.
- Healthcare Services and Processes:
  Encompasses healthcare delivery aspects such as care plans, consultations, decision-making,
  post-hospitalization instructions, and review of progress.
- Lifestyle and Supportive Care:
  Includes lifestyle factors and supportive care: diet, hydration, hygiene, physical activity,
  ability to perform daily activities.
- Surgical and Recovery Aspects:
  Includes terms related to surgical procedures, wound healing, recovery units, post-surgical care.
- Monitoring and Evaluation:
  Includes ongoing monitoring/evaluation terms: cardiac output, fluid intake, urination, etc.

Rules:
- Evaluate ONLY the provided candidate terms.
- Annotate only the term itself, not the surrounding phrase.
- Be very precise: every character matters.
- If boundaries are incorrect, return corrected boundaries as character offsets relative to the sentence.
- If a candidate contains multiple medical terms, SPLIT into multiple spans.
- If the term does not fit any category above, DROP it.
- If uncertain, KEEP it and set uncertain=true.

Return JSON ONLY. No extra text.
"""

RESPONSE_SCHEMA = {
    "name": "PostSpotterBatchResult",
    "schema": {
        "type": "object",
        "properties": {
            "results": {
                "type": "object",
                "additionalProperties": {
                    "type": "object",
                    "properties": {
                        "decision": {"type": "string", "enum": ["DROP", "KEEP", "TRIM", "SPLIT"]},
                        "uncertain": {"type": "boolean"},
                        "category": {
                            "anyOf": [
                                {"type": "null"},
                                {"type": "integer", "minimum": 1, "maximum": 7},
                            ]
                        },
                        "reason_code": {"type": ["string", "null"]},
                        "spans": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "start": {"type": "integer"},
                                    "end": {"type": "integer"},
                                    "text": {"type": "string"},
                                },
                                "required": ["start", "end", "text"],
                                "additionalProperties": False,
                            },
                        },
                    },
                    "required": ["decision", "uncertain", "spans"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["results"],
        "additionalProperties": False,
    },
}


def normalize(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def sentence_spans_with_offsets(snippet: str) -> List[Tuple[int, int]]:
    spans = []
    start = 0
    for m in re.finditer(r"(?:(?<=[.!?])\s+|\n+)", snippet):
        end = m.end()
        if end > start:
            spans.append((start, end))
        start = end
    if start < len(snippet):
        spans.append((start, len(snippet)))
    return spans


def find_sentence_absolute(note_text: str, span_start: int, span_end: int, window: int = SENT_WINDOW) -> Tuple[str, int]:
    left = max(0, span_start - window)
    right = min(len(note_text), span_end + window)
    snippet = note_text[left:right]

    for s0, s1 in sentence_spans_with_offsets(snippet):
        abs0 = left + s0
        abs1 = left + s1
        if abs0 <= span_start <= abs1:
            return snippet[s0:s1], abs0

    return snippet, left


def extract_section_hits(note_text: str) -> List[Tuple[int, int, str]]:
    hits = []
    for m in SECTION_REGEX.finditer(note_text):
        header = re.sub(r"\s+", " ", m.group("header").strip())
        hits.append((m.start(), m.end(), header))
    hits.sort(key=lambda x: x[0])
    return hits


def section_for_offset(section_hits: List[Tuple[int, int, str]], offset: int) -> str:
    current = "UNKNOWN"
    for s, _, name in section_hits:
        if s <= offset:
            current = name
        else:
            break
    return current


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


def candidate_is_header_label(candidate_text: str) -> bool:
    t = normalize(candidate_text)
    t = t[:-1] if t.endswith(":") else t
    return t in HEADER_SET_NO_COLON


client = OpenAI()


def call_llm_batch(section: str, sentence: str, candidates: List[dict]) -> dict:
    payload = {
        "section": section,
        "sentence": sentence,
        "candidates": candidates,
        "output_requirements": {"offsets_relative_to_sentence": True, "json_only": True},
    }

    last_raw = None
    for attempt in range(MAX_RETRIES):
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                temperature=TEMPERATURE,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                ],
                response_format={"type": "json_schema", "json_schema": RESPONSE_SCHEMA},
            )
            raw = resp.choices[0].message.content
            return json.loads(raw)
        except Exception:
            pass

        try:
            if attempt == 0:
                resp = client.chat.completions.create(
                    model=MODEL,
                    temperature=TEMPERATURE,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                    ],
                )
            else:
                resp = client.chat.completions.create(
                    model=MODEL,
                    temperature=TEMPERATURE,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": (
                                "Your previous output was invalid. Output ONLY valid JSON matching this schema:\n"
                                + json.dumps(RESPONSE_SCHEMA["schema"], ensure_ascii=False)
                                + "\n\nINPUT:\n"
                                + json.dumps(payload, ensure_ascii=False)
                            ),
                        },
                    ],
                )
            last_raw = resp.choices[0].message.content.strip()
            return json.loads(last_raw)
        except Exception:
            last_raw = last_raw or ""

    return {
        "results": {
            str(c["id"]): {
                "decision": "KEEP",
                "uncertain": True,
                "category": None,
                "reason_code": "FALLBACK_JSON_PARSE_FAILED",
                "spans": [{"start": c["start"], "end": c["end"], "text": c["text"]}],
            }
            for c in candidates
        }
    }


def _safe_candidate_span(sentence: str, candidate: dict) -> dict:
    L = len(sentence)
    s0 = max(0, min(L, int(candidate["start"])))
    e0 = max(0, min(L, int(candidate["end"])))
    if e0 <= s0:
        s0, e0 = 0, min(L, max(1, L))
    return {"start": s0, "end": e0, "text": sentence[s0:e0]}


def validate_and_repair_result(sentence: str, candidate: dict, res: dict) -> dict:
    L = len(sentence)
    decision = res.get("decision", "KEEP")
    uncertain = bool(res.get("uncertain", False))
    category = res.get("category", None)
    reason_code = res.get("reason_code", None)
    spans = res.get("spans", [])

    if decision == "DROP":
        return {
            "decision": "DROP",
            "uncertain": uncertain,
            "category": category,
            "reason_code": reason_code,
            "spans": [],
        }

    if not spans:
        safe = _safe_candidate_span(sentence, candidate)
        return {
            "decision": "KEEP",
            "uncertain": True,
            "category": None,
            "reason_code": "NON_DROP_EMPTY_SPANS_FALLBACK",
            "spans": [safe],
        }

    repaired_spans = []
    for sp in spans:
        try:
            s = int(sp["start"])
            e = int(sp["end"])
            t = sp.get("text", "")
        except Exception:
            safe = _safe_candidate_span(sentence, candidate)
            return {
                "decision": "KEEP",
                "uncertain": True,
                "category": None,
                "reason_code": "SPAN_PARSE_FAILED_FALLBACK",
                "spans": [safe],
            }

        s = max(0, min(L, s))
        e = max(0, min(L, e))
        if e <= s:
            safe = _safe_candidate_span(sentence, candidate)
            return {
                "decision": "KEEP",
                "uncertain": True,
                "category": None,
                "reason_code": "INVALID_OFFSETS_FALLBACK",
                "spans": [safe],
            }

        substr = sentence[s:e]
        if normalize(substr) != normalize(t):
            if VALIDATION_MODE == "repair_text":
                t = substr
            else:
                safe = _safe_candidate_span(sentence, candidate)
                return {
                    "decision": "KEEP",
                    "uncertain": True,
                    "category": None,
                    "reason_code": "OFFSET_TEXT_MISMATCH_FALLBACK",
                    "spans": [safe],
                }

        repaired_spans.append({"start": s, "end": e, "text": t})

    return {
        "decision": decision,
        "uncertain": uncertain,
        "category": category,
        "reason_code": reason_code,
        "spans": repaired_spans,
    }


def run_pipeline(pred_csv: str, notes_csv: str, out_csv: str):
    preds = pd.read_csv(pred_csv)
    notes = pd.read_csv(notes_csv)

    note_text_col = "text" if "text" in notes.columns else notes.columns[-1]
    note_map: Dict[int, str] = dict(zip(notes["note_id"], notes[note_text_col]))

    outputs: List[dict] = []

    for note_id, g in preds.groupby("note_id"):
        note_text = note_map.get(note_id)
        if not isinstance(note_text, str) or not note_text:
            continue

        section_hits = extract_section_hits(note_text)
        buckets: Dict[Tuple[int, str, str], List[dict]] = defaultdict(list)

        for _, row in g.iterrows():
            start = int(row["start"])
            end = int(row["end"])
            raw_span_text = str(row["mention"])

            substring = note_text[start:end]
            mismatch = normalize(raw_span_text) != normalize(substring) and substring.strip() != ""
            span_text = substring if mismatch else raw_span_text

            if candidate_is_header_label(span_text):
                continue

            frac = candidate_overlaps_header_span_fraction(section_hits, start, end)
            if frac >= HEADER_OVERLAP_FRACTION_DROP:
                continue

            section = section_for_offset(section_hits, start)
            sentence, sent_abs_start = find_sentence_absolute(note_text, start, end)

            rel_start = start - sent_abs_start
            rel_end = end - sent_abs_start
            L = len(sentence)
            rel_start = max(0, rel_start)
            rel_end = min(L, rel_end)
            if rel_end <= rel_start:
                continue

            bucket_key = (sent_abs_start, sentence, section)
            buckets[bucket_key].append(
                {
                    "id": f"{note_id}:{start}:{end}",
                    "text": span_text,
                    "start": rel_start,
                    "end": rel_end,
                    "mismatch": mismatch,
                    "orig_start": start,
                    "orig_end": end,
                    "orig_text": raw_span_text,
                }
            )

        for (sent_abs_start, sentence, section), cands in buckets.items():
            llm_candidates = [{"id": c["id"], "text": c["text"], "start": c["start"], "end": c["end"]} for c in cands]
            llm_out = call_llm_batch(section=section, sentence=sentence, candidates=llm_candidates)
            results = llm_out.get("results", {}) if isinstance(llm_out, dict) else {}
            if not isinstance(results, dict):
                results = {}


            for c in cands:
                res = results.get(str(c["id"]))
                if not isinstance(res, dict):
                    if (
                        isinstance(res, list)
                        and res
                        and all(isinstance(x, dict) for x in res)
                        and all(("start" in x and "end" in x) for x in res)
                    ):
                        # Likely a list of span dicts; treat as a recovery path.
                        res = {
                            "decision": "SPLIT" if len(res) > 1 else "TRIM",
                            "uncertain": True,  # recovery heuristic
                            "category": None,
                            "reason_code": "MODEL_RETURNED_LIST_WRAPPED",
                            "spans": res,
                        }
                    else:
                        safe = _safe_candidate_span(sentence, c)
                        res = {
                            "decision": "KEEP",
                            "uncertain": True,
                            "category": None,
                            "reason_code": "INVALID_RESULT_SHAPE",
                            "spans": [safe],
                        }


                repaired = validate_and_repair_result(sentence, c, res)

                if repaired["decision"] == "DROP":
                    outputs.append(
                        {
                            "note_id": note_id,
                            "section": section,
                            "sentence_start": sent_abs_start,
                            "sentence": sentence,
                            "decision": "DROP",
                            "uncertain": repaired.get("uncertain", False),
                            "category": repaired.get("category", None),
                            "reason_code": repaired.get("reason_code", None),
                            "orig_start": c["orig_start"],
                            "orig_end": c["orig_end"],
                            "orig_text": c["orig_text"],
                            "candidate_text_used": c["text"],
                            "candidate_mismatch": c["mismatch"],
                            "new_start": None,
                            "new_end": None,
                            "new_text": None,
                        }
                    )
                    continue

                for sp in repaired["spans"]:
                    abs_s = sent_abs_start + int(sp["start"])
                    abs_e = sent_abs_start + int(sp["end"])
                    outputs.append(
                        {
                            "note_id": note_id,
                            "section": section,
                            "sentence_start": sent_abs_start,
                            "sentence": sentence,
                            "decision": repaired["decision"],
                            "uncertain": repaired.get("uncertain", False),
                            "category": repaired.get("category", None),
                            "reason_code": repaired.get("reason_code", None),
                            "orig_start": c["orig_start"],
                            "orig_end": c["orig_end"],
                            "orig_text": c["orig_text"],
                            "candidate_text_used": c["text"],
                            "candidate_mismatch": c["mismatch"],
                            "new_start": abs_s,
                            "new_end": abs_e,
                            "new_text": sp["text"],
                        }
                    )

    pd.DataFrame(outputs).to_csv(out_csv, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="Path to predictions CSV")
    ap.add_argument("--notes", required=True, help="Path to notes CSV")
    ap.add_argument("--out", required=True, help="Path to output CSV")
    args = ap.parse_args()
    run_pipeline(args.pred, args.notes, args.out)


if __name__ == "__main__":
    main()



#   python research/scripts/post_spotter_llm/post_spotter_llm.py \
#     --pred research/results/gliner_model_output/merged_gliner_ensemble_mentions_test_v2.csv \
#     --notes research/data/mimic-iv_notes_test_set.csv \
#     --out  research/results/post_spotter_llm/post_spotter_llm_output.csv