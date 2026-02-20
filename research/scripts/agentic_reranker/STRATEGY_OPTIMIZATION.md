# Reranking Strategy Optimization (Gold-vs-Predicted)

This document defines a general, low-cost optimization process for reranking and post-editing.

## Goals

- Improve linking quality (Recall@1, MRR, F1@1) against gold annotations.
- Avoid overfitting to one slice by validating on note-level holdout.
- Keep API spend controlled by separating:
  - expensive LLM reranking generation,
  - cheap offline strategy search.

## Process

1. Generate reranked output on a bounded subset (or full set with score gating).
2. Run offline strategy search over gold-vs-predicted using:
   - `research/scripts/agentic_reranker/search_strategies.py`
3. Select strategy by holdout performance (not tune performance).
4. Re-run evaluation with selected guardrails and record cost.

## Current Effective Defaults

From 5k-scale analysis, robust settings were:

- `allow_drop_action = False`
- `max_original_score_for_top1_change = 0.986`
- `min_confidence_for_top1_change = high`
- `apply_non_top1_reorders = False`

These settings prioritize safe top-1 corrections and avoid noisy candidate list churn.

## Generalization Beyond Reranking

Use gold-vs-predicted error buckets to decide when post-editing is more effective than reranking:

- Top-1 correct -> avoid edits (protect precision).
- Top-1 incorrect, gold appears in top-k -> reranking candidate.
- Gold absent in top-k -> reranking cannot fix; route to reannotation/post-editing:
  - span boundary correction,
  - mention normalization,
  - candidate expansion / retrieval repair.

## Reporting

Every experiment should save:

- `*_diff_report.json`
- `*_metrics.json` (including token usage and estimated USD cost)
- strategy search outputs (`*_strategy_search.csv`, `*_strategy_search.json`) when optimizing.

