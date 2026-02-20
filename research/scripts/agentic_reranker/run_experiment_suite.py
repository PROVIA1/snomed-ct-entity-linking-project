#!/usr/bin/env python3
"""
Run a suite of agentic reranker experiments from a JSON config.

This is intended for controlled comparison of agentic settings (backend, model,
guardrails, prompt budget, etc.) using the same experiment pipeline.
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

# Add parent directory to path
SCRIPTS_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(SCRIPTS_DIR))

from agentic_reranker.run_experiment import (  # noqa: E402
    DEFAULT_GOLD,
    DEFAULT_INPUT,
    RESULTS_DIR,
    _slugify_experiment_name,
    run_experiment,
)

RUN_EXPERIMENT_KEYS = set(inspect.signature(run_experiment).parameters.keys())
PATH_KEYS = {
    "input_path",
    "gold_path",
    "results_dir",
    "policies_path",
    "original_pred_path",
}


def _coerce_types(payload: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in payload.items():
        if key in PATH_KEYS and value is not None:
            out[key] = Path(value)
        else:
            out[key] = value
    return out


def _load_suite(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "experiments" not in data or not isinstance(data["experiments"], list):
        raise ValueError("Suite JSON must contain an 'experiments' list")
    return data


def _build_experiment_kwargs(
    defaults: dict[str, Any],
    experiment: dict[str, Any],
    index: int,
) -> tuple[str, dict[str, Any]]:
    merged = dict(defaults)
    merged.update(experiment)
    name = str(merged.pop("name", f"exp_{index}"))
    merged = _coerce_types(merged)

    kwargs = {k: v for k, v in merged.items() if k in RUN_EXPERIMENT_KEYS}
    kwargs.setdefault("experiment_name", _slugify_experiment_name(name))
    return name, kwargs


async def run_suite(
    suite_path: Path,
    continue_on_error: bool = False,
    max_experiments: int | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    suite = _load_suite(suite_path)
    suite_name = suite.get("name") or suite_path.stem
    defaults = dict(suite.get("defaults", {}))
    defaults = _coerce_types(defaults)
    defaults.setdefault("input_path", DEFAULT_INPUT)
    defaults.setdefault("gold_path", DEFAULT_GOLD)
    defaults.setdefault("results_dir", RESULTS_DIR)

    experiments = list(suite["experiments"])
    if max_experiments is not None:
        experiments = experiments[:max_experiments]

    print("=" * 80)
    print(f"EXPERIMENT SUITE: {suite_name}")
    print(f"Config file: {suite_path}")
    print(f"Experiments: {len(experiments)}")
    print(f"Dry run: {dry_run}")
    print("=" * 80)

    rows: list[dict[str, Any]] = []
    started = time.time()

    for i, exp in enumerate(experiments, start=1):
        exp_name, kwargs = _build_experiment_kwargs(defaults, dict(exp), i)
        print(f"\n[{i}/{len(experiments)}] {exp_name}")
        print(f"  backend={kwargs.get('backend')} model={kwargs.get('model')} "
              f"n={kwargs.get('n')} offset={kwargs.get('offset')}")
        if dry_run:
            rows.append(
                {
                    "suite_experiment": exp_name,
                    "status": "dry_run",
                    "backend": kwargs.get("backend"),
                    "model": kwargs.get("model"),
                    "n": kwargs.get("n"),
                    "offset": kwargs.get("offset"),
                }
            )
            continue

        try:
            payload = await run_experiment(**kwargs)
            row = {
                "suite_experiment": exp_name,
                "status": "ok",
                "backend": payload["config"]["backend"],
                "model": payload["config"]["model"],
                "n": payload["config"]["n"],
                "offset": payload["config"]["offset"],
                "macro_iou_after": payload["report_utils_after"]["macro_iou"],
                "macro_iou_delta": payload["report_utils_deltas"]["macro_iou"],
                "linking_accuracy_after": payload["report_utils_after"]["linking_accuracy"],
                "linking_accuracy_delta": payload["report_utils_deltas"]["linking_accuracy"],
                "tp_full_delta": payload["report_utils_deltas"]["tp_full"],
                "effective_top1_changed": payload["changes"]["effective_top1_changed"],
                "estimated_cost_usd": payload["usage"]["estimated_cost_usd"],
                "metrics_json": payload["paths"]["metrics_json"],
                "original_predictions": payload["paths"]["original_predictions"],
            }
            rows.append(row)
            print(
                f"  macro_iou_delta={row['macro_iou_delta']:+.6f} "
                f"link_acc_delta={row['linking_accuracy_delta']:+.6f} "
                f"cost=${row['estimated_cost_usd']:.4f}"
            )
        except Exception as exc:
            row = {
                "suite_experiment": exp_name,
                "status": "error",
                "error": str(exc),
                "backend": kwargs.get("backend"),
                "model": kwargs.get("model"),
                "n": kwargs.get("n"),
                "offset": kwargs.get("offset"),
            }
            rows.append(row)
            print(f"  ERROR: {exc}")
            if not continue_on_error:
                break

    elapsed = time.time() - started
    results_dir = Path(defaults["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    safe_suite = _slugify_experiment_name(suite_name)
    summary_json = results_dir / f"{safe_suite}_{stamp}_suite_summary.json"
    summary_csv = results_dir / f"{safe_suite}_{stamp}_suite_summary.csv"

    summary = {
        "suite_name": suite_name,
        "suite_path": str(suite_path),
        "elapsed_seconds": elapsed,
        "num_experiments_requested": len(experiments),
        "num_experiments_completed": len(rows),
        "rows": rows,
    }
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(summary_csv, index=False)

    print("\n" + "=" * 80)
    print(f"SUITE COMPLETE in {elapsed:.1f}s")
    print(f"Summary JSON: {summary_json}")
    print(f"Summary CSV:  {summary_csv}")
    if rows:
        ok = [r for r in rows if r.get("status") == "ok"]
        if ok:
            best = max(ok, key=lambda r: float(r.get("macro_iou_delta", -1e9)))
            print(
                "Best macro_iou_delta: "
                f"{best['macro_iou_delta']:+.6f} ({best['suite_experiment']})"
            )
    print("=" * 80)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a suite of agentic reranker experiments from JSON."
    )
    parser.add_argument(
        "--suite",
        type=Path,
        default=Path(__file__).parent / "experiment_suites" / "agentic_core_suite.json",
        help="Path to suite JSON file.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue executing remaining experiments after an error.",
    )
    parser.add_argument(
        "--max-experiments",
        type=int,
        default=None,
        help="Optional cap for number of experiments to run from suite.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned experiments without executing API calls.",
    )
    args = parser.parse_args()

    asyncio.run(
        run_suite(
            suite_path=args.suite,
            continue_on_error=args.continue_on_error,
            max_experiments=args.max_experiments,
            dry_run=args.dry_run,
        )
    )


if __name__ == "__main__":
    main()
