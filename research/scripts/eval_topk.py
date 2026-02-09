#!/usr/bin/env python3
"""
eval_topk.py

Evaluates end-to-end SNOMED concept linking using Recall@K and MRR.

1. Main (standard) evaluation: End-to-end concept linking
   - Recall@K and MRR computed over all gold mentions
   - Missing predictions count as errors

2. Linking-only performance (conditioned on correct spans)
   - Isolates concept linker quality independent of NER errors
   - Evaluated only on gold mentions with exact-span predictions
"""

from pathlib import Path
from typing import Dict, List, Tuple, Optional
from datetime import datetime
import pandas as pd
import argparse
import json


KS = [1, 5, 10, 20]
OUTPUT_DIR = Path("research/results/stage2_output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def normalize_concept_id(cid) -> str:
    """Normalize concept ID to string without decimal (handle float/int/str)."""
    if pd.isna(cid):
        return ""
    s = str(cid).strip()
    if s.endswith(".0"):
        s = s[:-2]
    return s


def parse_candidates(row) -> List[str]:
    """Parse concept_id and concept_candidates into a list of candidate IDs."""
    cands: List[str] = []
    top1 = row.get("concept_id")
    top1_norm = normalize_concept_id(top1)
    if top1_norm:
        cands.append(top1_norm)

    cc = row.get("concept_candidates")
    if pd.notna(cc) and str(cc).strip():
        for x in str(cc).split("|"):
            x_norm = normalize_concept_id(x)
            if x_norm and x_norm not in cands:
                cands.append(x_norm)
    return cands


def main():
    ap = argparse.ArgumentParser(description="Evaluate concept linking with Recall@K and MRR")
    ap.add_argument("--pred", required=True, help="Linked predictions CSV")
    ap.add_argument("--gold", required=True, help="Gold annotations CSV")
    ap.add_argument("--score-threshold", type=float, default=None,
                    help="Filter predictions by minimum linking score (e.g., 0.95, 0.98, 0.99)")
    args = ap.parse_args()

    pred = pd.read_csv(Path(args.pred))
    gold = pd.read_csv(Path(args.gold))

    # Filter by score threshold if specified
    if args.score_threshold is not None:
        if "score" not in pred.columns:
            raise ValueError("--score-threshold specified but 'score' column not found in predictions")
        orig_len = len(pred)
        pred["score"] = pd.to_numeric(pred["score"], errors="coerce")
        pred = pred[pred["score"] >= args.score_threshold].copy()
        print(f"Score threshold >= {args.score_threshold}: {len(pred):,}/{orig_len:,} predictions kept")

    # Keep only needed columns from gold
    gold = gold[["note_id", "concept_id", "start", "end"]].copy()

    # Normalize types
    pred["note_id"] = pred["note_id"].astype(str)
    gold["note_id"] = gold["note_id"].astype(str)

    for c in ["start", "end"]:
        pred[c] = pred[c].astype(int)
        gold[c] = gold[c].astype(int)

    gold["concept_id"] = gold["concept_id"].apply(normalize_concept_id)

    # Build prediction map: (note_id, start, end) -> candidate list
    pred_map: Dict[Tuple[str, int, int], List[str]] = {}
    for r in pred.itertuples(index=False):
        key = (str(r.note_id), int(r.start), int(r.end))
        row_dict = r._asdict() if hasattr(r, "_asdict") else dict(zip(pred.columns, r))
        cands = parse_candidates(row_dict)
        if not cands:
            continue
        if key not in pred_map or len(cands) > len(pred_map[key]):
            pred_map[key] = cands

    # Compute ranks for all gold mentions
    ranks: List[Optional[int]] = []
    ranks_exact_only: List[Optional[int]] = []
    covered_exact = 0

    for g in gold.itertuples(index=False):
        key = (str(g.note_id), int(g.start), int(g.end))
        gold_cid = g.concept_id

        cands = pred_map.get(key)
        if not cands:
            ranks.append(None)
            continue

        covered_exact += 1
        rnk = None
        for i, cid in enumerate(cands, start=1):
            if cid == gold_cid:
                rnk = i
                break
        ranks.append(rnk)
        ranks_exact_only.append(rnk)

    assert len(ranks_exact_only) == covered_exact, "Mismatch between ranks_exact_only and covered_exact"
    n = len(ranks)

    # Metric functions
    def recall_at_k(k: int) -> float:
        return sum(1 for r in ranks if r is not None and r <= k) / n if n else 0.0

    def mrr() -> float:
        return sum((1.0 / r) for r in ranks if r is not None and r > 0) / n if n else 0.0

    def recall_at_k_exact(k: int) -> float:
        denom = len(ranks_exact_only)
        return sum(1 for r in ranks_exact_only if r is not None and r <= k) / denom if denom else 0.0

    def mrr_exact() -> float:
        denom = len(ranks_exact_only)
        return sum((1.0 / r) for r in ranks_exact_only if r is not None and r > 0) / denom if denom else 0.0

    # Print results
    print("=" * 50)
    print("END-TO-END CONCEPT LINKING EVALUATION")
    if args.score_threshold is not None:
        print(f"(Score threshold: >= {args.score_threshold})")
    print("=" * 50)
    print(f"\nGold mentions: {n:,}")
    print(f"Predictions with exact span match: {covered_exact:,}/{n:,} ({covered_exact/n:.2%})" if n else "Coverage: n/a")

    print("\n--- Main Results (End-to-End) ---")
    for k in KS:
        print(f"Recall@{k}: {recall_at_k(k):.4f}")
    print(f"MRR: {mrr():.4f}")

    print("\n--- Linking-only given exact-span detection ---")
    print(f"Evaluated on: {covered_exact:,} mentions")
    for k in KS:
        print(f"Recall@{k}: {recall_at_k_exact(k):.4f}")
    print(f"MRR: {mrr_exact():.4f}")

    # Save results to file
    pred_name = Path(args.pred).stem
    threshold_str = f"_thresh{args.score_threshold:.3f}".replace(".", "p") if args.score_threshold is not None else ""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = OUTPUT_DIR / f"{pred_name}{threshold_str}_{timestamp}.json"

    results = {
        "pred_file": str(args.pred),
        "gold_file": str(args.gold),
        "score_threshold": args.score_threshold,
        "timestamp": timestamp,
        "gold_mentions": n,
        "exact_span_matches": covered_exact,
        "coverage_pct": round(covered_exact / n * 100, 2) if n else 0,
        "end_to_end": {
            "recall_at_k": {str(k): round(recall_at_k(k), 4) for k in KS},
            "mrr": round(mrr(), 4),
        },
        "linking_only": {
            "evaluated_mentions": covered_exact,
            "recall_at_k": {str(k): round(recall_at_k_exact(k), 4) for k in KS},
            "mrr": round(mrr_exact(), 4),
        },
    }

    output_file.write_text(json.dumps(results, indent=2))
    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()
