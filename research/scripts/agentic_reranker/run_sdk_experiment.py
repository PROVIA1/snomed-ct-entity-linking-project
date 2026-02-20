#!/usr/bin/env python3
"""
Compatibility wrapper for SDK-focused experiments.

This script now delegates to `run_experiment.py` so SDK and non-SDK experiments
share one implementation and metric pipeline.
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from agentic_reranker.run_experiment import (
    DEFAULT_GOLD,
    DEFAULT_INPUT,
    RESULTS_DIR,
    run_experiment,
)


async def run_sdk_experiment(
    n: int = 50,
    backend: str = "claude_code_sdk",
    model: str | None = "opus",
    concurrency: int = 3,
    offset: int = 0,
    top_k: int = 5,
    context_window_chars: int = 120,
    system_prompt_max_chars: int = 20000,
    max_tokens: int = 16000,
    thinking_budget: int = 10000,
    allow_drop_action: bool = False,
    max_original_score_for_top1_change: float | None = 0.986,
    max_top1_gap_for_change: float | None = None,
    min_confidence_for_top1_change: str | None = "high",
    apply_non_top1_reorders: bool = False,
    rerank_score_threshold: float | None = None,
    input_path: Path = DEFAULT_INPUT,
    gold_path: Path = DEFAULT_GOLD,
    results_dir: Path = RESULTS_DIR,
    original_pred_path: Path | None = None,
    experiment_name: str | None = None,
) -> dict:
    """Run SDK-oriented experiment using the unified experiment core."""
    if experiment_name is None:
        experiment_name = f"sdk_{model or 'default'}_{n}_offset{offset}"

    return await run_experiment(
        n=n,
        backend=backend,
        model=model,
        concurrency=concurrency,
        offset=offset,
        top_k=top_k,
        context_window_chars=context_window_chars,
        system_prompt_max_chars=system_prompt_max_chars,
        max_tokens=max_tokens,
        thinking_budget=thinking_budget,
        policies_path=None,
        allow_drop_action=allow_drop_action,
        max_original_score_for_top1_change=max_original_score_for_top1_change,
        max_top1_gap_for_change=max_top1_gap_for_change,
        min_confidence_for_top1_change=min_confidence_for_top1_change,
        apply_non_top1_reorders=apply_non_top1_reorders,
        rerank_score_threshold=rerank_score_threshold,
        input_path=input_path,
        gold_path=gold_path,
        results_dir=results_dir,
        original_pred_path=original_pred_path,
        experiment_name=experiment_name,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="SDK-focused reranking experiment (delegates to run_experiment.py)"
    )
    parser.add_argument("--n", type=int, default=50, help="Number of mentions to rerank")
    parser.add_argument(
        "--backend",
        default="claude_code_sdk",
        choices=["claude_code_sdk", "anthropic", "ollama", "nvidia", "openai", "gemini"],
    )
    parser.add_argument(
        "--model",
        default="opus",
        help="Model name (SDK: opus/sonnet/haiku; API backends: full model id)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=3,
        help="Parallel reranking calls (SDK defaults low for cost/stability)",
    )
    parser.add_argument("--offset", type=int, default=0, help="Row offset in input CSV")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--context-window-chars",
        type=int,
        default=120,
        help="Characters of left/right context around mention (default: 120).",
    )
    parser.add_argument(
        "--system-prompt-max-chars",
        type=int,
        default=20000,
        help="Maximum system prompt size in characters (default: 20000).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=16000,
        help="Max output tokens (default: 16000, must exceed thinking budget).",
    )
    parser.add_argument(
        "--thinking-budget",
        type=int,
        default=10000,
        help="Extended thinking budget (default: 10000).",
    )
    parser.add_argument(
        "--allow-drop-action",
        action="store_true",
        help="Allow action='drop' in final output (default: blocked for recall safety)",
    )
    parser.add_argument(
        "--max-original-score-for-top1-change",
        type=float,
        default=0.986,
        help="Only keep top-1 changes when original top score is <= this threshold. Use negative value to disable.",
    )
    parser.add_argument(
        "--max-top1-gap-for-change",
        type=float,
        default=-1.0,
        help=(
            "Only keep top-1 changes when (original top1 score - top2 score) is <= this threshold. "
            "Use a negative value to disable."
        ),
    )
    parser.add_argument(
        "--min-confidence-for-top1-change",
        default="high",
        choices=["low", "medium", "high"],
        help="Only keep top-1 changes at or above this confidence level.",
    )
    parser.add_argument(
        "--apply-non-top1-reorders",
        action="store_true",
        help="Allow candidate reorder changes when top-1 is unchanged (default: disabled).",
    )
    parser.add_argument(
        "--rerank-score-threshold",
        type=float,
        default=None,
        help="Only send mentions to LLM when original top score is <= this threshold (cost control).",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"Enriched Stage 2 input CSV (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--gold",
        type=Path,
        default=DEFAULT_GOLD,
        help=f"Gold annotations CSV for evaluation (default: {DEFAULT_GOLD})",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=RESULTS_DIR,
        help=f"Directory for experiment outputs (default: {RESULTS_DIR})",
    )
    parser.add_argument(
        "--original-predictions",
        type=Path,
        default=None,
        help=(
            "Optional path for eval-formatted baseline predictions CSV. "
            "If omitted, a stable per-input cache path is used."
        ),
    )
    parser.add_argument(
        "--experiment-name",
        default=None,
        help="Optional explicit experiment tag used in output filenames.",
    )
    args = parser.parse_args()

    asyncio.run(
        run_sdk_experiment(
            n=args.n,
            backend=args.backend,
            model=args.model,
            concurrency=args.concurrency,
            offset=args.offset,
            top_k=args.top_k,
            context_window_chars=args.context_window_chars,
            system_prompt_max_chars=args.system_prompt_max_chars,
            max_tokens=args.max_tokens,
            thinking_budget=args.thinking_budget,
            allow_drop_action=args.allow_drop_action,
            max_original_score_for_top1_change=(
                None if args.max_original_score_for_top1_change < 0
                else args.max_original_score_for_top1_change
            ),
            max_top1_gap_for_change=(
                None if args.max_top1_gap_for_change < 0
                else args.max_top1_gap_for_change
            ),
            min_confidence_for_top1_change=args.min_confidence_for_top1_change,
            apply_non_top1_reorders=args.apply_non_top1_reorders,
            rerank_score_threshold=args.rerank_score_threshold,
            input_path=args.input,
            gold_path=args.gold,
            results_dir=args.results_dir,
            original_pred_path=args.original_predictions,
            experiment_name=args.experiment_name,
        )
    )


if __name__ == "__main__":
    main()
