#!/usr/bin/env python3
"""
Search reranking post-processing strategies over large datasets (5k+ rows).

This is a cost-safe optimization pass: it does NOT call an LLM.
It replays previously generated reranker outputs with different guardrails and
evaluates impact against gold annotations.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

SCRIPTS_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(SCRIPTS_DIR))

from eval_topk import normalize_concept_id
from agentic_reranker.eval_diff import build_pred_map, compute_metrics, compute_ranks


CONF_LEVEL = {"low": 0, "medium": 1, "high": 2}


@dataclass(frozen=True)
class Strategy:
    allow_drop_action: bool
    allow_modify_span: bool
    apply_non_top1_reorders: bool
    min_confidence: str  # low|medium|high
    max_original_score_for_top1_change: Optional[float]

    @property
    def name(self) -> str:
        gate = (
            "none"
            if self.max_original_score_for_top1_change is None
            else f"{self.max_original_score_for_top1_change:.3f}"
        )
        return (
            f"drop={self.allow_drop_action}_"
            f"mod={self.allow_modify_span}_"
            f"nonTop1={self.apply_non_top1_reorders}_"
            f"minConf={self.min_confidence}_"
            f"scoreGate={gate}"
        )


def _normalize_pred_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["note_id"] = out["note_id"].astype(str)
    out["start"] = out["start"].astype(int)
    out["end"] = out["end"].astype(int)
    # Keep these mutable as string/object for strategy rewrites.
    if "concept_id" in out.columns:
        out["concept_id"] = out["concept_id"].astype(str)
    if "concept_candidates" in out.columns:
        out["concept_candidates"] = out["concept_candidates"].astype(str)
    if "score" in out.columns:
        out["score"] = pd.to_numeric(out["score"], errors="coerce").fillna(0.0).astype(float)
    return out


def _load_gold(gold_path: Path) -> pd.DataFrame:
    gold = pd.read_csv(gold_path)
    gold["note_id"] = gold["note_id"].astype(str)
    gold["start"] = gold["start"].astype(int)
    gold["end"] = gold["end"].astype(int)
    gold["concept_id"] = gold["concept_id"].apply(normalize_concept_id)
    return gold


def _confidence_ok(conf: str, min_conf: str) -> bool:
    conf = str(conf or "").strip().lower()
    min_conf = str(min_conf or "low").strip().lower()
    return CONF_LEVEL.get(conf, -1) >= CONF_LEVEL.get(min_conf, 0)


def _apply_strategy(
    original_df: pd.DataFrame,
    reranked_df: pd.DataFrame,
    strategy: Strategy,
) -> pd.DataFrame:
    out = original_df.copy()
    out["note_id"] = out["note_id"].astype(str)
    out["start"] = out["start"].astype(int)
    out["end"] = out["end"].astype(int)

    idx = {
        (str(r.note_id), int(r.start), int(r.end)): i
        for i, r in enumerate(out.itertuples(index=False))
    }

    for r in reranked_df.itertuples(index=False):
        key = (str(r.note_id), int(r.start), int(r.end))
        i = idx.get(key)
        if i is None:
            continue

        action = str(getattr(r, "raw_action", getattr(r, "action", "rerank")) or "rerank")
        changed_top1 = bool(getattr(r, "rerank_changed_top1", False))
        conf = str(getattr(r, "rerank_confidence", "") or "")
        score = float(getattr(r, "score", 0) or 0)

        if action == "drop" and not strategy.allow_drop_action:
            continue
        if action == "modify_span" and not strategy.allow_modify_span:
            continue
        if changed_top1 and strategy.max_original_score_for_top1_change is not None:
            if score > strategy.max_original_score_for_top1_change:
                continue
        if changed_top1 and not _confidence_ok(conf, strategy.min_confidence):
            continue
        if (not changed_top1) and (not strategy.apply_non_top1_reorders):
            continue

        if action == "drop":
            # Keep row but clear candidates; eval treats this as no prediction.
            out.at[i, "concept_id"] = ""
            out.at[i, "concept_candidates"] = ""
            out.at[i, "score"] = score
            continue

        # Standard rerank / modify span projection.
        out.at[i, "concept_id"] = str(getattr(r, "concept_id", "") or "")
        out.at[i, "concept_candidates"] = str(getattr(r, "concept_candidates", "") or "")
        out.at[i, "score"] = score
        if action == "modify_span" and strategy.allow_modify_span:
            out.at[i, "start"] = int(getattr(r, "start"))
            out.at[i, "end"] = int(getattr(r, "end"))
            if hasattr(r, "mention"):
                out.at[i, "mention"] = str(getattr(r, "mention"))

    return out


def _metric_report(
    before_map: dict,
    after_map: dict,
    gold_subset: pd.DataFrame,
) -> dict:
    n = len(gold_subset)
    before_ranks = compute_ranks(before_map, gold_subset)
    after_ranks = compute_ranks(after_map, gold_subset)
    mb = compute_metrics(before_ranks, n)
    ma = compute_metrics(after_ranks, n)
    return {
        "n_gold": n,
        "before": mb,
        "after": ma,
        "delta": {k: ma[k] - mb[k] for k in mb},
    }


def _split_note_ids(gold: pd.DataFrame, holdout_ratio: float, seed: int) -> tuple[set[str], set[str]]:
    ids = sorted(set(gold["note_id"].astype(str)))
    rng = random.Random(seed)
    rng.shuffle(ids)
    n_hold = max(1, int(len(ids) * holdout_ratio))
    hold = set(ids[:n_hold])
    tune = set(ids[n_hold:])
    if not tune:
        tune = hold
    return tune, hold


def _make_strategy_grid() -> list[Strategy]:
    strategies: list[Strategy] = []
    for allow_drop, allow_mod, non_top1, min_conf, gate in itertools.product(
        [False, True],
        [False, True],
        [False, True],
        ["low", "medium", "high"],
        [None, 0.98, 0.985, 0.986, 0.99],
    ):
        strategies.append(
            Strategy(
                allow_drop_action=allow_drop,
                allow_modify_span=allow_mod,
                apply_non_top1_reorders=non_top1,
                min_confidence=min_conf,
                max_original_score_for_top1_change=gate,
            )
        )
    return strategies


def run_search(
    original_predictions: Path,
    reranked_only: Path,
    gold_path: Path,
    output_json: Path,
    output_csv: Path,
    holdout_ratio: float = 0.4,
    seed: int = 42,
) -> None:
    print("=" * 72)
    print("RERANKING STRATEGY SEARCH (offline replay)")
    print("=" * 72)
    print(f"Original predictions: {original_predictions}")
    print(f"Reranked-only input:   {reranked_only}")
    print(f"Gold annotations:      {gold_path}")
    print(f"Holdout ratio:         {holdout_ratio}")
    print(f"Seed:                  {seed}")

    original_df = _normalize_pred_df(pd.read_csv(original_predictions))
    reranked_df = _normalize_pred_df(pd.read_csv(reranked_only))
    gold = _load_gold(gold_path)

    before_map = build_pred_map(original_df)
    tune_ids, holdout_ids = _split_note_ids(gold, holdout_ratio=holdout_ratio, seed=seed)
    gold_tune = gold[gold["note_id"].isin(tune_ids)].copy()
    gold_hold = gold[gold["note_id"].isin(holdout_ids)].copy()

    print(f"Gold mentions: total={len(gold)}, tune={len(gold_tune)}, holdout={len(gold_hold)}")
    print(f"Strategies to evaluate: {len(_make_strategy_grid())}")

    rows: list[dict] = []
    best = None
    best_score = None

    for i, s in enumerate(_make_strategy_grid(), start=1):
        after_df = _apply_strategy(original_df, reranked_df, s)
        after_map = build_pred_map(after_df)

        tune = _metric_report(before_map, after_map, gold_tune)
        hold = _metric_report(before_map, after_map, gold_hold)
        full = _metric_report(before_map, after_map, gold)

        row = {
            "strategy": s.name,
            "allow_drop_action": s.allow_drop_action,
            "allow_modify_span": s.allow_modify_span,
            "apply_non_top1_reorders": s.apply_non_top1_reorders,
            "min_confidence": s.min_confidence,
            "max_original_score_for_top1_change": s.max_original_score_for_top1_change,
            "delta_recall_at_1_tune": tune["delta"]["recall_at_1"],
            "delta_mrr_tune": tune["delta"]["mrr"],
            "delta_recall_at_1_holdout": hold["delta"]["recall_at_1"],
            "delta_mrr_holdout": hold["delta"]["mrr"],
            "delta_recall_at_1_full": full["delta"]["recall_at_1"],
            "delta_mrr_full": full["delta"]["mrr"],
        }
        rows.append(row)

        score = (row["delta_recall_at_1_tune"], row["delta_mrr_tune"])
        if best_score is None or score > best_score:
            best_score = score
            best = {
                "strategy": row,
                "tune_metrics": tune,
                "holdout_metrics": hold,
                "full_metrics": full,
            }

        if i % 10 == 0:
            print(f"  Evaluated {i}/{len(_make_strategy_grid())} strategies", end="\r")

    print()

    result_df = pd.DataFrame(rows).sort_values(
        by=["delta_recall_at_1_holdout", "delta_mrr_holdout", "delta_recall_at_1_tune", "delta_mrr_tune"],
        ascending=False,
    )
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(output_csv, index=False)

    payload = {
        "inputs": {
            "original_predictions": str(original_predictions),
            "reranked_only": str(reranked_only),
            "gold_annotations": str(gold_path),
            "holdout_ratio": holdout_ratio,
            "seed": seed,
        },
        "counts": {
            "gold_total": len(gold),
            "gold_tune": len(gold_tune),
            "gold_holdout": len(gold_hold),
            "strategies_evaluated": len(rows),
        },
        "best_by_tune": best,
        "top_20_by_holdout": result_df.head(20).to_dict(orient="records"),
    }
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if best:
        b = best["strategy"]
        print("\nBest tune strategy:")
        print(f"  {b['strategy']}")
        print(
            f"  Holdout delta Recall@1={b['delta_recall_at_1_holdout']:+.6f}, "
            f"MRR={b['delta_mrr_holdout']:+.6f}"
        )
        print(
            f"  Full delta Recall@1={b['delta_recall_at_1_full']:+.6f}, "
            f"MRR={b['delta_mrr_full']:+.6f}"
        )

    print(f"\nSaved strategy table: {output_csv}")
    print(f"Saved strategy report: {output_json}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Search reranking strategies offline using existing reranked outputs"
    )
    parser.add_argument("--original-predictions", type=Path, required=True)
    parser.add_argument("--reranked-only", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--holdout-ratio", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_search(
        original_predictions=args.original_predictions,
        reranked_only=args.reranked_only,
        gold_path=args.gold,
        output_json=args.output_json,
        output_csv=args.output_csv,
        holdout_ratio=args.holdout_ratio,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
