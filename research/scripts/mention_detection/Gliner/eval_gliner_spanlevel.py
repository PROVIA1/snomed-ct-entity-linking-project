#!/usr/bin/env python3
"""
Aligned span-level evaluation for GLiNER training pipeline.

Aligned assumptions:
- test.json examples are CHUNK-level:
    {"tokenized_text": [...], "ner": [[start_tok,end_tok,label], ...]}
- gold token spans use INCLUSIVE end (as in trainer
- GLiNER predict_entities returns char offsets with EXCLUSIVE end: [start, end)
- eval reconstructs chunk text as " ".join(tokens) (the only consistent option)
- char->token mapping uses ANY overlap (matches strict_span_mapping=False philosophy)

Metrics:
- STRICT: exact token boundaries + type
- OVERLAP: same type + any overlap, 1-to-1 match (binary)
- PARTIAL_IOU: same type + overlap, 1-to-1 match, IoU-weighted (soft)

Option:
- --prune_overlaps : apply score-based non-overlap pruning 
"""

import os, json, argparse
from dataclasses import dataclass
from typing import List, Tuple, Dict, Any, Optional
from collections import defaultdict

import torch
from tqdm import tqdm
from gliner import GLiNER


# ---------- utils ----------
def to_jsonable(x: Any) -> Any:
    if x is None or isinstance(x, (str, int, float, bool)): return x
    if isinstance(x, (list, tuple, set)): return [to_jsonable(i) for i in x]
    if isinstance(x, dict): return {str(k): to_jsonable(v) for k, v in x.items()}
    if hasattr(x, "__dict__"): return to_jsonable(vars(x))
    return str(x)

def build_joined_text_and_offsets(tokens: List[str]) -> Tuple[str, List[Tuple[int, int]]]:
    parts, offsets, pos = [], [], 0
    for i, tok in enumerate(tokens):
        if i > 0:
            parts.append(" ")
            pos += 1
        start = pos
        parts.append(tok)
        pos += len(tok)
        offsets.append((start, pos))
    return "".join(parts), offsets

def char_span_to_token_span_overlap(char_start: int, char_end_excl: int,
                                   offsets: List[Tuple[int,int]]) -> Tuple[Optional[int], Optional[int]]:
    st = et = None
    for idx, (ts, te) in enumerate(offsets):
        if char_start < te and char_end_excl > ts:  # ANY overlap
            if st is None: st = idx
            et = idx
    return st, et

@dataclass(frozen=True)
class Span:
    s: int
    e: int  # inclusive
    t: str
    def length(self) -> int:
        return self.e - self.s + 1

def overlap_len(a: Span, b: Span) -> int:
    return max(0, min(a.e, b.e) - max(a.s, b.s) + 1)

def iou(a: Span, b: Span) -> float:
    inter = overlap_len(a, b)
    if inter <= 0: return 0.0
    union = a.length() + b.length() - inter
    return inter / union if union else 0.0

def prf(tp: float, fp: float, fn: float) -> Dict[str,float]:
    p = tp/(tp+fp) if (tp+fp) else 0.0
    r = tp/(tp+fn) if (tp+fn) else 0.0
    f1 = 2*p*r/(p+r) if (p+r) else 0.0
    return {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn}

def greedy_match(gold: List[Span], pred: List[Span], score_fn, min_score: float = 1e-9):
    cands = []
    for gi, g in enumerate(gold):
        for pi, p in enumerate(pred):
            sc = score_fn(g, p)
            if sc >= min_score:
                cands.append((sc, gi, pi))
    cands.sort(reverse=True, key=lambda x: x[0])
    used_g, used_p, matches = set(), set(), []
    for sc, gi, pi in cands:
        if gi in used_g or pi in used_p: continue
        used_g.add(gi); used_p.add(pi)
        matches.append((gi, pi, sc))
    return matches

def eval_strict(gold: List[Span], pred: List[Span]) -> Dict[str,float]:
    gs, ps = set(gold), set(pred)
    tp = float(len(gs & ps))
    fp = float(len(ps - gs))
    fn = float(len(gs - ps))
    return prf(tp, fp, fn)

def eval_overlap_binary_same_type(gold: List[Span], pred: List[Span]) -> Dict[str,float]:
    tp = fp = fn = 0.0
    g_by, p_by = defaultdict(list), defaultdict(list)
    for g in gold: g_by[g.t].append(g)
    for p in pred: p_by[p.t].append(p)
    for t in set(g_by) | set(p_by):
        g_list, p_list = g_by.get(t, []), p_by.get(t, [])
        matches = greedy_match(g_list, p_list, score_fn=iou, min_score=1e-9)
        tp += float(len(matches))
        fp += float(len(p_list) - len(matches))
        fn += float(len(g_list) - len(matches))
    return prf(tp, fp, fn)

def eval_partial_iou_same_type(gold: List[Span], pred: List[Span]) -> Dict[str,float]:
    tp = fp = fn = 0.0
    g_by, p_by = defaultdict(list), defaultdict(list)
    for g in gold: g_by[g.t].append(g)
    for p in pred: p_by[p.t].append(p)
    for t in set(g_by) | set(p_by):
        g_list, p_list = g_by.get(t, []), p_by.get(t, [])
        matches = greedy_match(g_list, p_list, score_fn=iou, min_score=1e-9)
        iou_sum = float(sum(sc for _, _, sc in matches))
        tp += iou_sum
        fp += float(len(p_list)) - iou_sum
        fn += float(len(g_list)) - iou_sum
    return prf(tp, fp, fn)

def prune_overlaps_by_score(spans_scored: List[Tuple[Span, float]]) -> List[Tuple[Span, float]]:
    # higher score, then longer, then earlier start
    spans_scored.sort(key=lambda x: (-float(x[1]), -(x[0].e - x[0].s), x[0].s))
    chosen = []
    occupied = set()
    for sp, sc in spans_scored:
        if any(i in occupied for i in range(sp.s, sp.e+1)):
            continue
        chosen.append((sp, sc))
        for i in range(sp.s, sp.e+1):
            occupied.add(i)
    return chosen


def predict_token_spans(model: GLiNER, tokens: List[str], labels: List[str],
                        threshold: float, prune_overlaps: bool) -> List[Span]:
    text, offsets = build_joined_text_and_offsets(tokens)
    preds = model.predict_entities(text, labels=labels, threshold=threshold)

    spans_scored: List[Tuple[Span, float]] = []
    for p in preds:
        if not all(k in p for k in ("start","end","label")): continue
        cs = int(p["start"])
        ce_excl = int(p["end"])   # EXCLUSIVE end (confirmed)
        if ce_excl <= cs: continue
        st, et = char_span_to_token_span_overlap(cs, ce_excl, offsets)
        if st is None or et is None: continue
        sp = Span(int(st), int(et), str(p["label"]))
        sc = float(p.get("score", 0.0))
        spans_scored.append((sp, sc))

    # dedupe exact duplicates keeping max score
    best = {}
    for sp, sc in spans_scored:
        if sp not in best or sc > best[sp]:
            best[sp] = sc
    spans_scored = [(sp, sc) for sp, sc in best.items()]

    if prune_overlaps:
        spans_scored = prune_overlaps_by_score(spans_scored)

    return [sp for sp, _ in spans_scored]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--test_json", required=True)
    ap.add_argument("--entity_types", required=True)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--prune_overlaps", action="store_true",
                    help="Apply score-based non-overlap pruning .")
    ap.add_argument("--out_json", default="research/results/gliner_model_output/span_eval_report.json")
    args = ap.parse_args()

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    with open(args.entity_types, "r", encoding="utf-8") as f:
        labels = json.load(f)
    if not isinstance(labels, list) or not all(isinstance(x, str) for x in labels):
        raise ValueError("entity_types.json must be a JSON list of strings, e.g. [\"A\",\"B\",\"C\"].")

    with open(args.test_json, "r", encoding="utf-8") as f:
        test_data = json.load(f)

    model = GLiNER.from_pretrained(args.model_dir)
    model.eval()
    if device == "cuda":
        model.to("cuda")

    totals = {"strict": {"tp":0.0,"fp":0.0,"fn":0.0},
              "overlap":{"tp":0.0,"fp":0.0,"fn":0.0},
              "partial":{"tp":0.0,"fp":0.0,"fn":0.0}}
    per_type = {t: {"strict":{"tp":0.0,"fp":0.0,"fn":0.0},
                    "overlap":{"tp":0.0,"fp":0.0,"fn":0.0},
                    "partial":{"tp":0.0,"fp":0.0,"fn":0.0},
                    "counts":{"gold":0,"pred":0}} for t in labels}

    for ex in tqdm(test_data, total=len(test_data), desc="Evaluating"):
        tokens = ex["tokenized_text"]
        gold_raw = ex["ner"]

        gold = []
        for s, e, t in gold_raw:
            gold.append(Span(int(s), int(e), str(t)))

        pred = predict_token_spans(model, tokens, labels, args.threshold, args.prune_overlaps)

        ms = eval_strict(gold, pred)
        mo = eval_overlap_binary_same_type(gold, pred)
        mp = eval_partial_iou_same_type(gold, pred)

        for name, m in [("strict", ms), ("overlap", mo), ("partial", mp)]:
            totals[name]["tp"] += m["tp"]; totals[name]["fp"] += m["fp"]; totals[name]["fn"] += m["fn"]

        gold_by, pred_by = defaultdict(list), defaultdict(list)
        for g in gold: gold_by[g.t].append(g)
        for p in pred: pred_by[p.t].append(p)

        for t in labels:
            g_list, p_list = gold_by.get(t, []), pred_by.get(t, [])
            per_type[t]["counts"]["gold"] += len(g_list)
            per_type[t]["counts"]["pred"] += len(p_list)

            mts = eval_strict(g_list, p_list)
            mto = eval_overlap_binary_same_type(g_list, p_list)
            mtp = eval_partial_iou_same_type(g_list, p_list)
            for name, m in [("strict", mts), ("overlap", mto), ("partial", mtp)]:
                per_type[t][name]["tp"] += m["tp"]; per_type[t][name]["fp"] += m["fp"]; per_type[t][name]["fn"] += m["fn"]

    overall = {k: prf(**totals[k]) for k in totals}
    per_type_final = {t: {"strict": prf(**per_type[t]["strict"]),
                          "overlap": prf(**per_type[t]["overlap"]),
                          "partial": prf(**per_type[t]["partial"]),
                          "counts": per_type[t]["counts"]} for t in labels}

    def fmt(x): return f"{100*x:.2f}%"
    print("\n" + "="*100)
    print(f"GLiNER SPAN EVAL (ALIGNED) | thr={args.threshold} | prune_overlaps={bool(args.prune_overlaps)}")
    print("="*100)
    for k in ["strict","overlap","partial"]:
        m = overall[k]
        print(f"{k.upper():>7}  P={fmt(m['precision'])}  R={fmt(m['recall'])}  F1={fmt(m['f1'])}  "
              f"TP={m['tp']:.2f} FP={m['fp']:.2f} FN={m['fn']:.2f}")

    out_dir = os.path.dirname(args.out_json) or "."
    os.makedirs(out_dir, exist_ok=True)
    payload = {
        "threshold": args.threshold,
        "prune_overlaps": bool(args.prune_overlaps),
        "end_offset": "exclusive",
        "labels": labels,
        "num_examples": len(test_data),
        "overall_micro": overall,
        "per_type_micro": per_type_final,
        "notes": [
            "Chunk-level evaluation aligned to exported gliner_data/test.json.",
            "Pred char spans mapped to token spans using ANY-overlap on reconstructed ' '.join(tokens).",
        ],
    }
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(payload), f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {args.out_json}")

if __name__ == "__main__":
    main()


