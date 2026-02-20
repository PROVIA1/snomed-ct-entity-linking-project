#!/usr/bin/env python3
"""
Guideline-derived mock post-annotation workflow.

This script replays a human-like post-annotation pass with explicit, auditable
rules inspired by annotation guidance:
1) detect likely annotation artifacts (conservative drop),
2) relink candidates using literal/context rules,
3) evaluate IoU deltas.

It is intentionally deterministic and cheap to run.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

# Make local script imports work when run directly.
SCRIPTS_DIR = Path(__file__).parent.parent
import sys

sys.path.insert(0, str(SCRIPTS_DIR))

from evaluation.report_utils import (  # noqa: E402
    compute_combined_metrics,
    compute_iou_metrics,
    compute_linking_metrics,
    compute_span_metrics,
)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def _token_norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", _norm(text)).strip()


def _split_pipe(text: str) -> list[str]:
    if text is None:
        return []
    return [x.strip() for x in str(text).split("|")]


def _split_synonyms(text: str) -> list[str]:
    if text is None:
        return []
    out: list[str] = []
    for part in str(text).split(";;"):
        part = part.strip()
        if part:
            out.append(part)
    return out


@dataclass
class Candidate:
    concept_id: str
    fsn: str
    semantic_tag: str
    synonyms: list[str]

    @property
    def fsn_norm(self) -> str:
        return _token_norm(self.fsn)

    @property
    def syn_norms(self) -> list[str]:
        return [_token_norm(s) for s in self.synonyms]


def _build_candidates(row: pd.Series) -> list[Candidate]:
    cids = _split_pipe(row.get("concept_candidates", ""))
    fsns = _split_pipe(row.get("candidate_fsns", ""))
    tags = _split_pipe(row.get("candidate_semantic_tags", ""))
    syn_groups = _split_pipe(row.get("candidate_synonyms", ""))

    candidates: list[Candidate] = []
    for i, cid in enumerate(cids):
        fsn = fsns[i] if i < len(fsns) else ""
        tag = tags[i] if i < len(tags) else ""
        syns = _split_synonyms(syn_groups[i] if i < len(syn_groups) else "")
        candidates.append(
            Candidate(
                concept_id=str(cid),
                fsn=str(fsn),
                semantic_tag=_norm(tag),
                synonyms=syns,
            )
        )
    return candidates


def _compute_report_utils_metrics(pred_df: pd.DataFrame, gold_df: pd.DataFrame) -> dict:
    p = pred_df[["note_id", "start", "end", "concept_id"]].copy()
    g = gold_df[["note_id", "start", "end", "concept_id"]].copy()
    for d in (p, g):
        d["note_id"] = d["note_id"].astype(str)
        d["start"] = d["start"].astype(int)
        d["end"] = d["end"].astype(int)
        d["concept_id"] = pd.to_numeric(d["concept_id"], errors="coerce").fillna(0).astype("int64")
    m = {}
    m.update(compute_iou_metrics(p, g))
    m.update(compute_span_metrics(p, g))
    m.update(compute_linking_metrics(p, g))
    m.update(compute_combined_metrics(p, g))
    return m


def _best_exact_literal_candidate(
    mention_norm: str,
    candidates: list[Candidate],
) -> Optional[Candidate]:
    exact: list[Candidate] = []
    for c in candidates:
        if mention_norm == c.fsn_norm:
            exact.append(c)
            continue
        if any(mention_norm == s for s in c.syn_norms):
            exact.append(c)
    if len(exact) == 1:
        return exact[0]
    return None


def _find_by_keywords(candidates: Iterable[Candidate], keywords: list[str]) -> Optional[Candidate]:
    kws = [_token_norm(k) for k in keywords]
    for c in candidates:
        fsn = c.fsn_norm
        syns = c.syn_norms
        for kw in kws:
            if kw and kw in fsn:
                return c
            if any(kw in s for s in syns):
                return c
    return None


def _find_by_fsn_terms(candidates: Iterable[Candidate], terms: list[str]) -> Optional[Candidate]:
    req = [_token_norm(t) for t in terms if _token_norm(t)]
    if not req:
        return None
    for c in candidates:
        fsn = c.fsn_norm
        if all(t in fsn for t in req):
            return c
    return None


def _candidate_by_id(candidates: Iterable[Candidate], concept_id: str) -> Optional[Candidate]:
    for c in candidates:
        if str(c.concept_id) == str(concept_id):
            return c
    return None


def _is_exam_header(mention_raw: str, mention_norm: str) -> bool:
    if str(mention_raw).strip().endswith(":"):
        return True
    return mention_norm in {"gen", "heent", "resp", "cv", "abd", "ext", "neuro", "psych"}


def _apply_guideline_rules(
    merged_df: pd.DataFrame,
    mention_stats_path: Optional[Path],
    score_guard: float = 0.995,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply deterministic mock post-annotation workflow rules."""
    out_rows = []
    audit_rows = []

    mention_stats = None
    if mention_stats_path and mention_stats_path.exists():
        mention_stats = pd.read_csv(mention_stats_path)
        mention_stats["mention_norm"] = mention_stats["mention_norm"].fillna("").astype(str)
        mention_stats["total"] = pd.to_numeric(mention_stats["total"], errors="coerce").fillna(0).astype(int)
        mention_stats["gold_rate"] = pd.to_numeric(mention_stats["gold_rate"], errors="coerce").fillna(1.0)
        mention_stats = mention_stats.set_index("mention_norm")

    for row in merged_df.itertuples(index=False):
        row_s = pd.Series(row._asdict())
        note_id = str(row_s["note_id"])
        start = int(row_s["start"])
        end = int(row_s["end"])
        mention = str(row_s.get("mention", ""))
        mention_norm = _token_norm(mention)
        context_before = _norm(row_s.get("context_before", ""))
        context_after = _norm(row_s.get("context_after", ""))
        note_text = str(row_s.get("note_text", "") or "")
        score = float(row_s.get("score", 0.0) or 0.0)
        orig_concept = str(row_s.get("concept_id", ""))
        candidates = _build_candidates(row_s)

        action = "keep"
        reason = "no_rule_triggered"
        new_concept = orig_concept

        # Rule A: conservative drop from training priors.
        if mention_stats is not None and mention_norm in mention_stats.index:
            stat = mention_stats.loc[mention_norm]
            if int(stat["total"]) >= 50 and float(stat["gold_rate"]) <= 0.02 and score <= score_guard:
                action = "drop"
                reason = "train_prior_low_gold_rate"

        # Rule A2: obvious truncated artifact mention.
        if action != "drop" and mention_norm == "alert and":
            action = "drop"
            reason = "guideline_truncated_mention"

        if action != "drop":
            if note_text:
                left_raw = note_text[max(0, start - 140):start]
                right_raw = note_text[end:min(len(note_text), end + 140)]
            else:
                left_raw = str(row_s.get("context_before", "") or "")
                right_raw = str(row_s.get("context_after", "") or "")
            ctx_tok = _token_norm(f"{left_raw} {right_raw}")
            left_tok = _token_norm(left_raw)

            # Rule B: explicit guideline edge case - no known allergies.
            if "no known allerg" in mention_norm:
                c = _find_by_keywords(candidates, ["allergic disposition", "allergy"])
                if c and c.concept_id != new_concept:
                    new_concept = c.concept_id
                    action = "relink"
                    reason = "guideline_no_known_allergies"

            # Rule C: explicit guideline edge case - steristrips in place.
            if action == "keep" and "steristrip" in mention_norm:
                c = _find_by_keywords(candidates, ["steristrip", "adhesive skin closure"])
                if c and c.concept_id != new_concept:
                    new_concept = c.concept_id
                    action = "relink"
                    reason = "guideline_steristrips"

            # Rule D: section headers should usually map to examination/procedure concepts.
            if action == "keep" and _is_exam_header(mention, mention_norm):
                exam_cands = [
                    c for c in candidates
                    if ("exam" in c.fsn_norm or "examination" in c.fsn_norm) and c.semantic_tag == "procedure"
                ]
                if exam_cands:
                    c = exam_cands[0]
                    if c.concept_id != new_concept:
                        new_concept = c.concept_id
                        action = "relink"
                        reason = "guideline_section_header_exam"

            # Rule E: literal-first mapping (guideline: map to text, not implication),
            # guarded by confidence to reduce downside.
            if action == "keep" and score <= score_guard:
                c = _best_exact_literal_candidate(mention_norm, candidates)
                if c and c.concept_id != new_concept:
                    new_concept = c.concept_id
                    action = "relink"
                    reason = "guideline_literal_exact_match"

            # Rule F: generic finding preference when mention is generic but top concept is site-specific.
            # Conservative list to avoid broad regressions.
            if action == "keep" and score <= 0.992:
                generic_terms = {"pain", "tenderness", "swelling", "edema", "mass", "weakness"}
                if mention_norm in generic_terms:
                    generic = _find_by_keywords(candidates, [mention_norm])
                    if generic:
                        site_words = {"abdominal", "renal", "arm", "leg", "left", "right", "chest", "neck"}
                        top = candidates[0] if candidates else None
                        if top and any(w in top.fsn_norm for w in site_words):
                            if generic.concept_id != new_concept:
                                new_concept = generic.concept_id
                                action = "relink"
                                reason = "guideline_generic_finding_over_site_specific"

            # Additional context-driven guideline rules (can override earlier relinks).
            c: Optional[Candidate] = None
            if mention_norm == "clear":
                mental = (
                    "mental status" in ctx_tok
                    or "clear and coherent" in ctx_tok
                    or "level of consciousness" in ctx_tok
                )
                pulmonary = (
                    "lungs" in ctx_tok
                    or "breath sounds" in ctx_tok
                    or "to auscultation" in ctx_tok
                    or "wheezing" in ctx_tok
                    or "rhonchi" in ctx_tok
                )
                if mental:
                    c = _find_by_fsn_terms(candidates, ["state of mind"])
                    if c and c.concept_id != new_concept:
                        new_concept = c.concept_id
                        action = "relink"
                        reason = "guideline_clear_mental_status"
                elif pulmonary:
                    c = _find_by_fsn_terms(candidates, ["breath sounds"])
                    if c and c.concept_id != new_concept:
                        new_concept = c.concept_id
                        action = "relink"
                        reason = "guideline_clear_pulmonary_exam"

            if mention_norm == "intact":
                sensory = (
                    "sensory" in ctx_tok
                    or "t2 l1" in ctx_tok
                    or "c5 c6" in ctx_tok
                    or ("l2" in ctx_tok and "s1 s2" in ctx_tok)
                )
                if sensory:
                    c = _find_by_fsn_terms(candidates, ["normal sensation"])
                    if c and c.concept_id != new_concept:
                        new_concept = c.concept_id
                        action = "relink"
                        reason = "guideline_intact_sensory_exam"

            if mention_norm == "intubated":
                c = _find_by_fsn_terms(candidates, ["insertion of endotracheal tube"])
                if c and c.concept_id != new_concept:
                    new_concept = c.concept_id
                    action = "relink"
                    reason = "guideline_intubated_procedure_specific"

            if mention_norm == "afebrile":
                c = _find_by_fsn_terms(candidates, ["temperature normal"])
                if c and c.concept_id != new_concept:
                    new_concept = c.concept_id
                    action = "relink"
                    reason = "guideline_afebrile_temperature_normal"

            if mention_norm == "pain":
                current = _candidate_by_id(candidates, new_concept)
                if current and current.fsn_norm == "pain finding":
                    m = re.search(
                        r"(chest|abdominal|abdomen|ruq|luq|epigastr[a-z0-9]*|scrot[a-z0-9]*|knee|hand|right lower extremity|left lower extremity)\s*$",
                        left_tok,
                    )
                    if m:
                        tok = m.group(1)
                        if tok == "chest":
                            c = _find_by_fsn_terms(candidates, ["chest pain"])
                        elif tok in {"abdominal", "abdomen", "ruq", "luq"} or tok.startswith("epigastr"):
                            c = (
                                _find_by_fsn_terms(candidates, ["right upper quadrant pain"])
                                or _find_by_fsn_terms(candidates, ["abdominal pain"])
                            )
                        elif tok.startswith("scrot"):
                            c = _find_by_fsn_terms(candidates, ["scrotum"])
                        elif tok == "knee":
                            c = _find_by_fsn_terms(candidates, ["knee"])
                        elif tok == "hand":
                            c = _find_by_fsn_terms(candidates, ["hand pain"])
                        else:
                            c = _find_by_fsn_terms(candidates, ["lower limb"])
                        if c and c.concept_id != new_concept:
                            new_concept = c.concept_id
                            action = "relink"
                            reason = "guideline_pain_context_specific_site"

            if mention_norm == "blood pressure":
                monitor_ctx = (
                    "monitor" in ctx_tok
                    or "checked her blood pressure" in ctx_tok
                    or "follow up" in ctx_tok
                )
                finding_ctx = (
                    "well controlled" in ctx_tok
                    or "response to exercise" in ctx_tok
                    or "effect on blood pressure" in ctx_tok
                )
                if monitor_ctx:
                    c = _find_by_fsn_terms(candidates, ["blood pressure monitoring"])
                    if c and c.concept_id != new_concept:
                        new_concept = c.concept_id
                        action = "relink"
                        reason = "guideline_blood_pressure_monitoring_context"
                elif finding_ctx:
                    c = _find_by_fsn_terms(candidates, ["blood pressure finding"])
                    if c and c.concept_id != new_concept:
                        new_concept = c.concept_id
                        action = "relink"
                        reason = "guideline_blood_pressure_finding_context"

            if mention_norm == "skin":
                after = right_raw.lower()
                if ":" in after or str(mention).strip().endswith(":") or "skin :" in ctx_tok:
                    c = _find_by_fsn_terms(candidates, ["examination of skin"])
                    if c and c.concept_id != new_concept:
                        new_concept = c.concept_id
                        action = "relink"
                        reason = "guideline_skin_exam_header"

            if mention_norm == "ph":
                numeric_after = bool(re.search(r"\b[0-9]+\.[0-9]+\b", right_raw))
                blood_gas_ctx = (
                    "pco2" in ctx_tok
                    or "po2" in ctx_tok
                    or "nitrite" in ctx_tok
                    or "leuk" in ctx_tok
                )
                if numeric_after or blood_gas_ctx:
                    c = _find_by_fsn_terms(candidates, ["ph measurement"])
                    if c and c.concept_id != new_concept:
                        new_concept = c.concept_id
                        action = "relink"
                        reason = "guideline_ph_measurement_context"

            if mention_norm == "knee":
                local = _token_norm(f"{left_raw[-60:]} {right_raw[:60]}")
                if re.search(r"\bleft\b|\blle\b", local):
                    c = _find_by_fsn_terms(candidates, ["structure of left knee region"])
                    if c and c.concept_id != new_concept:
                        new_concept = c.concept_id
                        action = "relink"
                        reason = "guideline_knee_laterality_left"
                elif re.search(r"\bright\b|\brle\b", local):
                    c = _find_by_fsn_terms(candidates, ["structure of right knee region"])
                    if c and c.concept_id != new_concept:
                        new_concept = c.concept_id
                        action = "relink"
                        reason = "guideline_knee_laterality_right"

            if mention_norm == "mri":
                head_ctx = any(
                    token in ctx_tok
                    for token in (
                        "head",
                        "brain",
                        "neuro",
                        "stroke",
                        "infarct",
                        "caudate",
                        "pca territory",
                        "mr head",
                    )
                )
                if head_ctx:
                    c = _find_by_fsn_terms(candidates, ["magnetic resonance imaging of head"])
                    if not c:
                        c = _find_by_fsn_terms(candidates, ["magnetic resonance imaging of brain"])
                    if c and c.concept_id != new_concept:
                        new_concept = c.concept_id
                        action = "relink"
                        reason = "guideline_mri_head_context"

            if mention_norm == "incision":
                wound_ctx = any(
                    token in ctx_tok
                    for token in (
                        "wound care",
                        "drainage",
                        "dressing",
                        "staples",
                        "clean and dry",
                        "soak the incision",
                        "incision is",
                        "surgical incision",
                        "draining",
                        "ridge along",
                        "redness",
                        "drain from incision",
                        "well healed",
                        "healing well",
                        "check your incision",
                        "incisions",
                        "post op",
                        "after surgery",
                        "operation",
                    )
                )
                procedure_exempt = any(
                    token in ctx_tok
                    for token in ("site from osh", "at the site from", "internal jugular", "ij")
                )
                if wound_ctx and not procedure_exempt:
                    c = _find_by_fsn_terms(candidates, ["surgical incision wound"])
                    if c and c.concept_id != new_concept:
                        new_concept = c.concept_id
                        action = "relink"
                        reason = "guideline_incision_wound_context"

        if action != "drop":
            out_rows.append(
                {
                    "note_id": note_id,
                    "start": start,
                    "end": end,
                    "mention": mention,
                    "concept_id": new_concept,
                    "concept_candidates": row_s.get("concept_candidates", ""),
                    "score": score,
                }
            )

        audit_rows.append(
            {
                "note_id": note_id,
                "start": start,
                "end": end,
                "mention": mention,
                "original_concept_id": orig_concept,
                "new_concept_id": new_concept if action != "drop" else "",
                "action": action,
                "reason": reason,
                "score": score,
                "context_before": context_before,
                "context_after": context_after,
            }
        )

    out_df = pd.DataFrame(out_rows)
    if out_df.empty:
        out_df = pd.DataFrame(columns=["note_id", "start", "end", "mention", "concept_id", "concept_candidates", "score"])
    audit_df = pd.DataFrame(audit_rows)
    return out_df, audit_df


def _attach_context(input_df: pd.DataFrame, enriched_df: pd.DataFrame) -> pd.DataFrame:
    e = enriched_df.copy()
    e["note_id"] = e["note_id"].astype(str)
    e["start"] = e["start"].astype(int)
    e["end"] = e["end"].astype(int)
    e["key"] = list(zip(e.note_id, e.start, e.end))

    # Build compact context windows from note text if not already present.
    if "context_before" not in e.columns or "context_after" not in e.columns:
        before = []
        after = []
        for r in e.itertuples(index=False):
            txt = str(getattr(r, "note_text", "") or "")
            s = int(r.start)
            en = int(r.end)
            left = txt[max(0, s - 80):s].replace("\n", " ").replace("\r", " ")
            right = txt[en:min(len(txt), en + 80)].replace("\n", " ").replace("\r", " ")
            before.append(left)
            after.append(right)
        e["context_before"] = before
        e["context_after"] = after

    i = input_df.copy()
    i["note_id"] = i["note_id"].astype(str)
    i["start"] = i["start"].astype(int)
    i["end"] = i["end"].astype(int)
    i["key"] = list(zip(i.note_id, i.start, i.end))

    keep_cols = [
        "key",
        "candidate_fsns",
        "candidate_semantic_tags",
        "candidate_synonyms",
        "candidate_scores",
        "context_before",
        "context_after",
        "note_text",
    ]
    merged = i.merge(e[keep_cols], on="key", how="left")
    merged["score"] = pd.to_numeric(merged.get("score"), errors="coerce").fillna(0.0)
    return merged


def main() -> None:
    ap = argparse.ArgumentParser(description="Mock guideline-driven post-annotation workflow.")
    ap.add_argument("--input", type=Path, required=True, help="Predictions CSV with concept_id/top1 + candidates.")
    ap.add_argument("--enriched", type=Path, required=True, help="Enriched CSV with candidate metadata + note text.")
    ap.add_argument("--gold", type=Path, default=None, help="Optional gold CSV for evaluation.")
    ap.add_argument("--mention-stats", type=Path, default=None, help="Optional training mention stats CSV.")
    ap.add_argument("--output-pred", type=Path, required=True, help="Output post-annotated predictions CSV.")
    ap.add_argument("--output-audit", type=Path, required=True, help="Output rule audit CSV.")
    ap.add_argument("--output-metrics", type=Path, required=True, help="Output metrics JSON.")
    args = ap.parse_args()

    pred = pd.read_csv(args.input, dtype=str)
    enriched = pd.read_csv(args.enriched, dtype=str)

    merged = _attach_context(pred, enriched)
    out_pred, audit = _apply_guideline_rules(
        merged_df=merged,
        mention_stats_path=args.mention_stats,
    )

    args.output_pred.parent.mkdir(parents=True, exist_ok=True)
    args.output_audit.parent.mkdir(parents=True, exist_ok=True)
    args.output_metrics.parent.mkdir(parents=True, exist_ok=True)
    out_pred.to_csv(args.output_pred, index=False)
    audit.to_csv(args.output_audit, index=False)

    payload = {
        "inputs": {
            "input": str(args.input),
            "enriched": str(args.enriched),
            "gold": str(args.gold) if args.gold else None,
            "mention_stats": str(args.mention_stats) if args.mention_stats else None,
        },
        "counts": {
            "input_rows": int(len(pred)),
            "output_rows": int(len(out_pred)),
            "audit_rows": int(len(audit)),
            "drops": int((audit["action"] == "drop").sum()),
            "relinks": int((audit["action"] == "relink").sum()),
            "keeps": int((audit["action"] == "keep").sum()),
        },
        "rule_counts": audit["reason"].value_counts(dropna=False).to_dict(),
    }

    if args.gold:
        gold = pd.read_csv(args.gold, dtype=str)
        gold["note_id"] = gold["note_id"].astype(str)
        gold["start"] = gold["start"].astype(int)
        gold["end"] = gold["end"].astype(int)
        gold["concept_id"] = gold["concept_id"].astype(str)

        base_eval = _compute_report_utils_metrics(pred.copy(), gold.copy())
        new_eval = _compute_report_utils_metrics(out_pred.copy(), gold.copy())
        deltas = {
            k: new_eval[k] - base_eval[k]
            for k in ("macro_iou", "span_precision", "span_recall", "linking_accuracy", "tp_full")
            if k in base_eval and k in new_eval
        }
        payload["evaluation"] = {
            "before": base_eval,
            "after": new_eval,
            "delta": deltas,
        }

    args.output_metrics.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("Saved predictions:", args.output_pred)
    print("Saved audit:", args.output_audit)
    print("Saved metrics:", args.output_metrics)
    if "evaluation" in payload:
        d = payload["evaluation"]["delta"]
        print(
            "macro_iou delta:",
            f"{d.get('macro_iou', 0.0):+.6f}",
            "span_p delta:",
            f"{d.get('span_precision', 0.0):+.6f}",
            "span_r delta:",
            f"{d.get('span_recall', 0.0):+.6f}",
            "link_acc delta:",
            f"{d.get('linking_accuracy', 0.0):+.6f}",
        )


if __name__ == "__main__":
    main()
