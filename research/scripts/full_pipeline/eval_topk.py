#!/usr/bin/env python3
"""
eval_topk.py

Keeps the old EXACT-span Top-K + MRR evaluation,
and adds a SIMPLE span-only stage-1 diagnostic summary:

- total gold annotations
- total predicted annotations
- gold exact-span hits (a pred span exactly equals a gold span)
- gold partial hits (gold span has at least one overlapping pred span, but no exact match)
- gold missed (gold span has no overlapping pred span)
- predicted-not-anywhere (pred span overlaps no gold span in the same note)

No concept-correct@K bucket printouts.
"""

from pathlib import Path
from typing import Dict, List, Tuple, Optional
import pandas as pd
import argparse


PRED_PATH = Path("research/results/concept_mapping/predictions_linked.csv")
# GOLD_PATH = Path("research/data/test_annotations.csv")
GOLD_PATH = Path("research/data/test_annotations_cleaned.csv")

KS = [1, 5, 10, 20, 50, 100, 500]


def normalize_concept_id(cid) -> str:
    """Normalize concept ID to string without decimal (handle float/int/str)."""
    if pd.isna(cid):
        return ""
    s = str(cid).strip()
    # Remove .0 suffix from float-formatted IDs
    if s.endswith(".0"):
        s = s[:-2]
    return s


def parse_candidates(row) -> List[str]:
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


def overlaps(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    # Assumes [start, end) end-exclusive (your glue outputs end-exclusive)
    return a_start < b_end and b_start < a_end


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="Linked predictions CSV")
    ap.add_argument("--gold", required=True, help="Gold annotations CSV")
    args = ap.parse_args()

    pred = pd.read_csv(Path(args.pred))
    gold = pd.read_csv(Path(args.gold))

    # keep only needed columns from gold
    gold = gold[["note_id", "concept_id", "start", "end"]].copy()


    # normalize types
    pred["note_id"] = pred["note_id"].astype(str)
    gold["note_id"] = gold["note_id"].astype(str)

    for c in ["start", "end"]:
        pred[c] = pred[c].astype(int)
        gold[c] = gold[c].astype(int)

    gold["concept_id"] = gold["concept_id"].astype(str)

    # -------------------------
    # PART 1: Exact-span Top-K + MRR (unchanged)
    # -------------------------
    pred_map: Dict[Tuple[str, int, int], List[str]] = {}
    for r in pred.itertuples(index=False):
        key = (str(r.note_id), int(r.start), int(r.end))
        row_dict = r._asdict() if hasattr(r, "_asdict") else dict(zip(pred.columns, r))
        cands = parse_candidates(row_dict)
        if not cands:
            continue
        if key not in pred_map or len(cands) > len(pred_map[key]):
            pred_map[key] = cands

    ranks: List[Optional[int]] = []
    ranks_exact_only: List[Optional[int]] = []   # NEW

    covered_exact = 0

    for g in gold.itertuples(index=False):
        key = (str(g.note_id), int(g.start), int(g.end))
        gold_cid = normalize_concept_id(g.concept_id)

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

    n = len(ranks)


    def recall_at_k(k: int) -> float:
        return sum(1 for r in ranks if r is not None and r <= k) / n if n else 0.0

    def mrr() -> float:
        return sum((1.0 / r) for r in ranks if r is not None and r > 0) / n if n else 0.0
    
    def recall_at_k_exact(k: int) -> float:
        return (
            sum(1 for r in ranks_exact_only if r is not None and r <= k) / len(ranks_exact_only)
            if ranks_exact_only else 0.0
        )

    def mrr_exact() -> float:
        return (
            sum((1.0 / r) for r in ranks_exact_only if r is not None and r > 0) / len(ranks_exact_only)
            if ranks_exact_only else 0.0
        )


    print(f"Gold rows: {n:,}")
    print(
        f"Pred coverage (exact span key present): {covered_exact:,}/{n:,} = {covered_exact/n:.2%}"
        if n
        else "Coverage: n/a"
    )
    for k in KS:
        print(f"Recall@{k}: {recall_at_k(k):.4f}")
    print(f"MRR: {mrr():.4f}")

    print("\n=== Concept retrieval conditioned on EXACT-span coverage only ===")
    print(f"Exact-covered rows: {covered_exact:,}")
    for k in KS:
        print(f"Recall@{k} | exact-span: {recall_at_k_exact(k):.4f}")
    print(f"MRR | exact-span: {mrr_exact():.4f}")


    # -------------------------
    # PART 2: Stage-1 span-only diagnostics
    # -------------------------
    # Build per-note lists for overlap checks
    gold_by_note: Dict[str, List[Tuple[int, int]]] = {}
    for r in gold.itertuples(index=False):
        gold_by_note.setdefault(str(r.note_id), []).append((int(r.start), int(r.end)))

    pred_by_note: Dict[str, List[Tuple[int, int]]] = {}
    for r in pred.itertuples(index=False):
        pred_by_note.setdefault(str(r.note_id), []).append((int(r.start), int(r.end)))

    # Gold-side buckets
    gold_total = len(gold)
    pred_total = len(pred)

    gold_exact_hits = 0
    gold_partial_hits = 0
    gold_missed = 0

    # For partial match concept evaluation
    partial_concept_correct = 0
    partial_concept_wrong = 0
    partial_ranks: List[Optional[int]] = []  # For Recall@K on partial matches

    # for fast exact lookup
    pred_exact_set = set((str(r.note_id), int(r.start), int(r.end)) for r in pred.itertuples(index=False))

    # Build pred lookup with concept candidates
    pred_by_note_with_concepts: Dict[str, List[Tuple[int, int, List[str]]]] = {}
    for r in pred.itertuples(index=False):
        row_dict = r._asdict() if hasattr(r, "_asdict") else dict(zip(pred.columns, r))
        cands = parse_candidates(row_dict)
        pred_by_note_with_concepts.setdefault(str(r.note_id), []).append(
            (int(r.start), int(r.end), cands)
        )

    for g in gold.itertuples(index=False):
        nid = str(g.note_id)
        gs, ge = int(g.start), int(g.end)
        gold_cid = normalize_concept_id(g.concept_id)

        if (nid, gs, ge) in pred_exact_set:
            gold_exact_hits += 1
            continue

        # any overlap with any pred span in same note?
        best_overlap_cands = None
        best_overlap_ratio = 0.0

        for ps, pe, cands in pred_by_note_with_concepts.get(nid, []):
            if overlaps(gs, ge, ps, pe):
                # Calculate overlap ratio to pick best match
                overlap_start = max(gs, ps)
                overlap_end = min(ge, pe)
                overlap_len = overlap_end - overlap_start
                gold_len = ge - gs
                ratio = overlap_len / gold_len if gold_len > 0 else 0

                if ratio > best_overlap_ratio:
                    best_overlap_ratio = ratio
                    best_overlap_cands = cands

        if best_overlap_cands is not None:
            gold_partial_hits += 1

            # Check if correct concept is in candidates
            rnk = None
            for i, cid in enumerate(best_overlap_cands, start=1):
                if cid == gold_cid:
                    rnk = i
                    break
            partial_ranks.append(rnk)

            if rnk == 1:
                partial_concept_correct += 1
            else:
                partial_concept_wrong += 1
        else:
            gold_missed += 1

    # Pred-side: predicted spans that don't overlap ANY gold span in same note
    pred_not_anywhere = 0
    for p in pred.itertuples(index=False):
        nid = str(p.note_id)
        ps, pe = int(p.start), int(p.end)
        hit = False
        for gs, ge in gold_by_note.get(nid, []):
            if overlaps(ps, pe, gs, ge):
                hit = True
                break
        if not hit:
            pred_not_anywhere += 1
    

    print("\n=== Stage-1 span-only summary ===")
    print(f"Gold annotations (total):      {gold_total:,}")
    print(f"Predicted annotations (total): {pred_total:,}")
    print(f"Gold exact hits:               {gold_exact_hits:,} ({gold_exact_hits/gold_total:.2%})")
    print(f"Gold partial hits:             {gold_partial_hits:,} ({gold_partial_hits/gold_total:.2%})")
    print(f"Gold missed:                   {gold_missed:,} ({gold_missed/gold_total:.2%})")
    print(f"Predicted not anywhere:        {pred_not_anywhere:,} ({pred_not_anywhere/pred_total:.2%})")

    # Partial match concept evaluation
    if gold_partial_hits > 0:
        def partial_recall_at_k(k: int) -> float:
            return sum(1 for r in partial_ranks if r is not None and r <= k) / len(partial_ranks)

        def partial_mrr() -> float:
            return sum((1.0 / r) for r in partial_ranks if r is not None and r > 0) / len(partial_ranks)

        print("\n=== Concept retrieval on PARTIAL-span matches ===")
        print(f"Partial-match rows: {gold_partial_hits:,}")
        print(f"Concept correct @1: {partial_concept_correct:,} ({partial_concept_correct/gold_partial_hits:.2%})")
        print(f"Concept wrong @1:   {partial_concept_wrong:,} ({partial_concept_wrong/gold_partial_hits:.2%})")
        for k in KS:
            print(f"Recall@{k} | partial-span: {partial_recall_at_k(k):.4f}")
        print(f"MRR | partial-span: {partial_mrr():.4f}")


if __name__ == "__main__":
    main()

# python research/scripts/full_pipeline/eval_topk.py

# python research/scripts/full_pipeline/eval_topk.py \
#   --pred research/results/gliner_short_v2/test_predictions_final_only_vote1_linked_hybrid.csv \
#   --gold research/data/test_annotations_cleaned.csv

#  research/results/full_pipeline/merged_gliner_ensemble_mentions_test__linked.csv
#research/results/full_pipeline/merged_gliner_ensemble_mentions_test__hybrid_linked.csv

# 