#!/usr/bin/env python3
"""
NOTE-LEVEL-ish evaluation for GLiNER using nervaluate (ROBUST).

Pipeline:
- Load chunked test set: tokenized_text + gold token spans ("ner")
- Reconstruct normalized text from tokens (single spaces)
- Run GLiNER predict_entities(text, labels=..., threshold=...)
- Map predicted char spans -> token spans via offsets overlap
- Prune overlaps by score (then longer, then earlier start)
- Convert gold/pred spans -> BIO
- Evaluate with nervaluate 
- Save JSON safely 

Install:
  pip install nervaluate
"""

import os
import json
import argparse
from typing import List, Tuple, Any, Dict, Optional

import torch
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

from gliner import GLiNER
from nervaluate.evaluator import Evaluator  
from sklearn.metrics import confusion_matrix
import pandas as pd



# =========================
# JSON-SAFE CONVERSION
# =========================

def to_jsonable(obj: Any) -> Any:
    """Recursively convert nervaluate outputs into JSON-serializable Python types."""
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if hasattr(obj, "to_dict") and callable(getattr(obj, "to_dict")):
        return to_jsonable(obj.to_dict())
    if hasattr(obj, "__dict__"):
        return to_jsonable(vars(obj))
    return str(obj)


def metric_block(x: Any) -> Dict[str, Any]:
    """Normalize one metric block into a dict (dict or EvaluationResult-like object)."""
    if isinstance(x, dict):
        return x
    if hasattr(x, "to_dict") and callable(getattr(x, "to_dict")):
        d = x.to_dict()
        return d if isinstance(d, dict) else {}
    if hasattr(x, "__dict__"):
        d = vars(x)
        return d if isinstance(d, dict) else {}
    return {}


def get_prf(d: Dict[str, Any]) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Extract precision/recall/f1 across common key variants."""
    if not isinstance(d, dict):
        return None, None, None

    def _get(keys):
        for k in keys:
            if k in d and d[k] is not None:
                try:
                    return float(d[k])
                except Exception:
                    pass
        return None

    p = _get(["precision", "prec"])
    r = _get(["recall", "rec"])
    f1 = _get(["f1", "f1_score", "f1-score"])
    return p, r, f1


# =========================
# NERVALUATE NORMALIZATION
# =========================

def normalize_nervaluate_output(out: Any) -> Dict[str, Any]:
    """
    Normalize Evaluator.evaluate() output across nervaluate versions.

    Possibilities observed:
      - dict with keys {"results", "results_by_tag", ...}
      - tuple length 2: (results, results_by_tag)
      - tuple length 4: (results, results_by_tag, result_indices, result_indices_by_tag)
      - dict that is just 'results' (older-ish)
    """
    if isinstance(out, dict):
        if "results" in out and "results_by_tag" in out:
            return out
        # treat it as results-only dict
        return {
            "results": out,
            "results_by_tag": out.get("results_by_tag", {}),
            "result_indices": out.get("result_indices"),
            "result_indices_by_tag": out.get("result_indices_by_tag"),
        }

    if isinstance(out, tuple) and len(out) == 4:
        results, results_by_tag, result_indices, result_indices_by_tag = out
        return {
            "results": results,
            "results_by_tag": results_by_tag,
            "result_indices": result_indices,
            "result_indices_by_tag": result_indices_by_tag,
        }

    if isinstance(out, tuple) and len(out) == 2:
        results, results_by_tag = out
        return {
            "results": results,
            "results_by_tag": results_by_tag,
            "result_indices": None,
            "result_indices_by_tag": None,
        }

    raise RuntimeError(f"Unexpected Evaluator.evaluate() return format: {type(out)}")


# =========================
# TEXT RECONSTRUCTION + OFFSETS
# =========================

def build_joined_text_and_offsets(tokens: List[str]) -> Tuple[str, List[Tuple[int, int]]]:
    """Join tokens with single spaces and compute [start,end) offsets for each token."""
    parts: List[str] = []
    offsets: List[Tuple[int, int]] = []
    pos = 0
    for i, tok in enumerate(tokens):
        if i > 0:
            parts.append(" ")
            pos += 1
        start = pos
        parts.append(tok)
        pos += len(tok)
        end = pos
        offsets.append((start, end))
    return "".join(parts), offsets


def char_span_to_token_span_overlap(
    char_start: int,
    char_end_excl: int,
    offsets: List[Tuple[int, int]],
) -> Tuple[Optional[int], Optional[int]]:
    """Map [char_start,char_end_excl) to token span [start_tok,end_tok] by ANY overlap."""
    start_tok = None
    end_tok = None
    for idx, (t_start, t_end) in enumerate(offsets):
        if char_start < t_end and char_end_excl > t_start:
            if start_tok is None:
                start_tok = idx
            end_tok = idx
    return start_tok, end_tok


# =========================
# SPANS -> BIO
# =========================

def spans_to_bio(num_tokens: int, spans: List[List[Any]]) -> List[str]:
    """Convert token spans [start_tok,end_tok,label] into BIO tags."""
    tags = ["O"] * num_tokens
    for s, e, lab in spans:
        s = int(s); e = int(e)
        if s < 0 or e >= num_tokens or s > e:
            continue
        if tags[s] != "O":
            # safety net; overlaps should be pruned already
            continue
        tags[s] = f"B-{lab}"
        for i in range(s + 1, e + 1):
            if tags[i] == "O":
                tags[i] = f"I-{lab}"
    return tags


# =========================
# PRUNE OVERLAPS BY SCORE
# =========================

def prune_overlaps_by_score(mapped: List[List[Any]]) -> List[List[Any]]:
    """
    mapped: [start_tok, end_tok, label, score]
    Keep non-overlapping spans by:
      - higher score
      - longer span
      - earlier start
    """
    mapped.sort(key=lambda x: (-float(x[3]), -(int(x[1]) - int(x[0])), int(x[0])))

    chosen: List[List[Any]] = []
    occupied = set()

    for s, e, lab, score in mapped:
        s = int(s); e = int(e)
        if s > e:
            continue
        if any(i in occupied for i in range(s, e + 1)):
            continue
        chosen.append([s, e, lab])  # drop score for BIO conversion
        for i in range(s, e + 1):
            occupied.add(i)

    chosen.sort(key=lambda x: (x[0], x[1]))
    return chosen


# =========================
# GLiNER PREDICTION (CHAR -> TOK)
# =========================

def predict_spans_char_to_tok(
    model: GLiNER,
    tokens: List[str],
    labels: List[str],
    threshold: float,
    end_inclusive: bool = False,
    debug_char_end: bool = False,
) -> List[List[Any]]:
    """
    Predict on reconstructed text, map char spans -> token spans, prune overlaps.
    Returns: [start_tok, end_tok, label]
    """
    text, offsets = build_joined_text_and_offsets(tokens)
    preds = model.predict_entities(text, labels=labels, threshold=threshold)

    mapped: List[List[Any]] = []
    for p in preds:
        if "start" not in p or "end" not in p or "label" not in p:
            continue

        char_start = int(p["start"])
        char_end = int(p["end"])

        # convert to exclusive end if needed
        char_end_excl = (char_end + 1) if end_inclusive else char_end
        if char_end_excl <= char_start:
            continue

        if debug_char_end:
            print("DBG label=", p.get("label"))
            print("DBG p.text=", repr(p.get("text", "")))
            print("DBG slice_excl=", repr(text[char_start:char_end]))
            print("DBG slice_incl=", repr(text[char_start:char_end + 1]))
            debug_char_end = False

        st, et = char_span_to_token_span_overlap(char_start, char_end_excl, offsets)
        if st is None or et is None:
            continue

        score = float(p.get("score", 0.0))
        mapped.append([st, et, str(p["label"]), score])

    return prune_overlaps_by_score(mapped)


# =========================
# NERVALUATE EVAL
# =========================

def evaluate_with_nervaluate(
    y_true: List[List[str]],
    y_pred: List[List[str]],
    entity_types: List[str],
) -> Dict[str, Any]:
    evaluator = Evaluator(y_true, y_pred, tags=entity_types, loader="list")

    # Summary reports (these are quite helpful and stable across versions)
    print("\n" + "=" * 80)
    print("NERVALUATE SUMMARY (ALL SCENARIOS)")
    print("=" * 80)
    try:
        print(evaluator.summary_report())
    except Exception:
        pass

    print("\n" + "=" * 80)
    print("NERVALUATE SUMMARY (PER-ENTITY)")
    print("=" * 80)
    try:
        print(evaluator.summary_report(mode="entities"))
    except Exception:
        pass

    normalized = normalize_nervaluate_output(evaluator.evaluate())
    results = normalized.get("results", {})
    results_by_tag = normalized.get("results_by_tag", {})

    print("\n" + "=" * 80)
    print("OVERALL (STRICT/EXACT/PARTIAL/ENT_TYPE)")
    print("=" * 80)

    for k in ["strict", "exact", "partial", "ent_type"]:
        if k not in results:
            continue
        blk = metric_block(results[k])
        p, r, f1 = get_prf(blk)
        if p is None or r is None or f1 is None:
            continue
        print(f"{k.upper():>8}:  P={p:.2%}  R={r:.2%}  F1={f1:.2%}")

    if isinstance(results_by_tag, dict) and results_by_tag:
        print("\n" + "=" * 80)
        print("PER-TYPE (STRICT)")
        print("=" * 80)
        for t in entity_types:
            tb = results_by_tag.get(t, {})
            if not tb:
                continue
            blk = metric_block(tb.get("strict", tb))
            p, r, f1 = get_prf(blk)
            if p is None or r is None or f1 is None:
                continue
            print(f"{t:25s}  P={p:.2%}  R={r:.2%}  F1={f1:.2%}")

    return normalized

def save_confusion_matrix(
    y_true_seqs: List[List[str]],
    y_pred_seqs: List[List[str]],
    out_dir: str,
    prefix: str = "confusion_matrix",
):
    # Flatten token sequences
    y_true = [lab for seq in y_true_seqs for lab in seq]
    y_pred = [lab for seq in y_pred_seqs for lab in seq]

    labels = sorted(set(y_true) | set(y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    # JSON
    cm_json = {"labels": labels, "matrix": cm.tolist()}
    json_path = os.path.join(out_dir, f"{prefix}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(cm_json, f, indent=2, ensure_ascii=False)

    # CSV (readable)
    csv_path = os.path.join(out_dir, f"{prefix}.csv")
    df = pd.DataFrame(cm, index=labels, columns=labels)
    df.to_csv(csv_path)

    print("\nSaved confusion matrix:")
    print(f"  - {json_path}")
    print(f"  - {csv_path}")



# =========================
# MAIN
# =========================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--test_json", required=True)
    ap.add_argument("--entity_types", required=True)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out_json", default="research/results/gliner_model_output/nervaluate_report.json")
    ap.add_argument("--debug_char_end_once", action="store_true")
    ap.add_argument(
        "--end_inclusive",
        action="store_true",
        help="Use only if debug confirms end is inclusive. Your debug showed it's exclusive, so leave this OFF.",
    )
    args = ap.parse_args()

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    with open(args.entity_types, "r", encoding="utf-8") as f:
        labels = json.load(f)

    with open(args.test_json, "r", encoding="utf-8") as f:
        test_data = json.load(f)

    model = GLiNER.from_pretrained(args.model_dir)
    model.eval()
    if device == "cuda":
        model.to("cuda")

    y_true: List[List[str]] = []
    y_pred: List[List[str]] = []

    debug_flag = args.debug_char_end_once

    for ex in tqdm(test_data, desc="Evaluating", total=len(test_data)):
        tokens = ex["tokenized_text"]
        gold_spans = ex["ner"]

        pred_spans = predict_spans_char_to_tok(
            model=model,
            tokens=tokens,
            labels=labels,
            threshold=args.threshold,
            end_inclusive=args.end_inclusive,
            debug_char_end=debug_flag,
        )
        debug_flag = False

        y_true.append(spans_to_bio(len(tokens), gold_spans))
        y_pred.append(spans_to_bio(len(tokens), pred_spans))

    normalized = evaluate_with_nervaluate(y_true, y_pred, labels)

    out_dir = os.path.dirname(args.out_json) or "."
    os.makedirs(out_dir, exist_ok=True)

    save_confusion_matrix(
        y_true_seqs=y_true,
        y_pred_seqs=y_pred,
        out_dir=out_dir,
        prefix=f"confusion_matrix_thr_{args.threshold}",
    )

    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    payload = {
        "threshold": args.threshold,
        "end_inclusive": bool(args.end_inclusive),
        "labels": labels,
        "num_examples": len(test_data),
        "nervaluate": normalized,
    }
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(payload), f, indent=2, ensure_ascii=False)

    print(f"\nSaved {args.out_json}")


if __name__ == "__main__":
    main()



#tocheck 
# python research/scripts/mention_detection/Gliner/eval_nervaluate_gliner.py \
#   --model_dir research/models/gliner_model_output/final_model \
#   --test_json research/data/gliner_data/test.json \
#   --entity_types research/data/gliner_data/entity_types.json \
#   --threshold 0.5 \
#   --device cuda 

#   --debug_char_end_once

# for t in 0.3 0.4 0.5 0.6 0.7; do #for different thresholds
#   python research/scripts/mention_detection/Gliner/eval_nervaluate_gliner.py \
#     --model_dir research/models/gliner_model_output/final_model \
#     --test_json research/data/gliner_data/test.json \
#     --entity_types research/data/gliner_data/entity_types.json \
#     --threshold $t \
#     --device cuda \
#     --out_json research/results/gliner_model_output/nervaluate_thr_${t}.json
# done

