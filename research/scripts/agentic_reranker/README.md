# Agentic Reranker

LLM-based candidate reranking for SNOMED CT entity linking. Takes top-k candidates from Stage 2 (embedding-based linker) and produces a reranked ordering using LLM reasoning informed by annotation guidelines and clinical context.

All commands below are run from the repository root.

## Prerequisites

- Python environment with project dependencies installed
- Enriched Stage 2 CSV (not plain Stage 2 output)
- One backend configured:
  - `claude_code_sdk` (default in `run_reranking.py`, no API key)
  - `anthropic` (`ANTHROPIC_API_KEY`)
  - `gemini` (`GEMINI_API_KEY`)
  - `openai` (`OPENAI_API_KEY`)
  - `nvidia` (`NVIDIA_API_KEY`)
  - `ollama` (local server)

Quick bootstrap:

```bash
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

## Architecture

**Tool-free enriched prompt design**: All candidate data (FSNs, synonyms, definitions, parent concepts, defining relationships) is embedded directly in the prompt from the Stage 2 enriched CSV. The agent has a single tool (`submit_reranking`) and completes in 1 API call per mention, dramatically reducing latency compared to multi-turn tool-use agents.

Only a local context window around the mention is sent to the model (left/right snippets), not the full note body. The system prompt is also capped for cost control.

```
Enriched Stage 2 CSV
  (candidates + FSNs, synonyms, definitions, parents, relationships)
     |
     v
+------------------------------+
| Agentic Reranker             |
|  - Annotation guidelines     |
|  - Clinical note context     |
|  - Candidate enrichment data |
|  - Conservative reranking    |
+------------------------------+
     |
     v
  submit_reranking(ranked_concept_ids, confidence, reasoning)
     |
     v
  Reranked Predictions CSV
```

### Conservative Reranking Philosophy

The agent follows a conservative reranking strategy learned from error analysis:

- **Default action**: Keep the original embedding-based ordering unless there is strong evidence to change it
- **When to keep**: High embedding score agreement, no clear annotation guideline violations, ambiguous context
- **When to change**: Clear semantic tag mismatch, annotation guideline violation, unambiguous clinical context
- **Annotation conventions**: Labs/vitals map to observable entities (not procedures), generic mentions map to generic concepts (not specific variants), anatomical locations map to body structures (not clinical findings)

## File Structure

```
agentic_reranker/
├── __init__.py              # Package exports (RerankerConfig, RerankingAgent, etc.)
├── config.py                # RerankerConfig dataclass
├── agent.py                 # RerankingAgent, data classes, system prompt, LLM backends
├── tools.py                 # submit_reranking tool definition and handlers
├── local_cache.py           # Simple local JSON cache utility
├── guidelines.py            # Load annotation guidelines for system prompt
├── prompts.py               # Prompt template loader
├── prompts/                 # Prompt templates (system/user/tuning)
├── run_reranking.py         # CLI entry point (batch + interactive modes)
├── run_experiment.py        # Unified experiment runner (all backends)
├── run_sdk_experiment.py    # Compatibility wrapper with SDK-focused defaults
├── run_experiment_suite.py  # Multi-experiment suite runner from JSON configs
├── experiment_suites/       # Reusable suite definitions (JSON)
├── run_instruction_tuning.py # Extract reranking policies from prediction-vs-gold analysis
├── eval_diff.py             # Before vs after evaluation (Recall@K, MRR, per-mention diffs)
├── e2e_test.py              # End-to-end test on real data
└── README.md                # This file
```

## Configuration

`RerankerConfig` centralizes all settings:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `model` | `None` | LLM model name (falls back to env var, then backend default) |
| `backend` | `"anthropic"` | LLM backend |
| `max_turns` | `10` | Max agent loop turns before fallback to original ordering |
| `top_k` | `5` | Number of candidates to present |
| `context_window_chars` | `120` | Left/right context characters per mention in prompt |
| `system_prompt_max_chars` | `20000` | Hard cap on system prompt length for cost control |
| `concurrency` | `5` | Parallel API calls for batch reranking |
| `max_tokens` | `4096` | Max output tokens per API call |
| `thinking_budget` | `0` | Extended thinking budget (0 = disabled) |
| `guidelines_dir` | `None` | Override annotation guidelines path |
| `prompts_dir` | `None` | Override prompt templates directory |
| `policies_path` | `None` | Path to instruction-tuned policies JSON |
| `autosave_interval` | `100` | Checkpoint frequency |
| `enable_cache` | `False` | Enable local file-backed cache for reranking outputs |
| `cache_dir` | `None` | Override cache directory |

**Model resolution order**: explicit `model` > `ANTHROPIC_MODEL` env var > backend default.

## Backends

| Backend | Flag | API Key | Default Model |
|---------|------|---------|---------------|
| Anthropic | `--backend anthropic` | `ANTHROPIC_API_KEY` | Claude Sonnet |
| Claude Agent SDK | `--backend claude_code_sdk` | (uses local Claude) | `opus` |
| Ollama | `--backend ollama` | None (local) | `qwen2.5:32b-instruct-q4_K_M` |
| NVIDIA NIM | `--backend nvidia` | `NVIDIA_API_KEY` | `meta/llama-3.3-70b-instruct` |
| OpenAI | `--backend openai` | `OPENAI_API_KEY` | `gpt-4o` |
| Gemini | `--backend gemini` | `GEMINI_API_KEY` | `gemini-2.5-flash` |

The Claude Agent SDK backend must be run **outside** of Claude Code (nesting is not allowed). It supports extended thinking via `--thinking-budget`.

`run_reranking.py` defaults to `--backend claude_code_sdk`.

## Input Format

The input CSV must be the **enriched** Stage 2 output. Required columns:

| Column | Description |
|--------|-------------|
| `note_id` | Clinical note identifier |
| `note_text` | Full clinical note text |
| `start`, `end` | Character span offsets |
| `mention` | Detected entity text |
| `concept_candidates` | Pipe-delimited candidate concept IDs |
| `candidate_scores` | Pipe-delimited embedding scores |
| `candidate_fsns` | Pipe-delimited Fully Specified Names (**required**) |
| `candidate_semantic_tags` | Pipe-delimited semantic tags |
| `candidate_synonyms` | Pipe-delimited synonyms (`;;` within candidates) |
| `candidate_definitions` | Pipe-delimited text definitions |
| `candidate_parents` | Pipe-delimited parents (`;;` within, `concept_id:term` format) |
| `candidate_relationships` | Pipe-delimited defining relationships (`;;` within) |

## Usage

### Batch Reranking

```bash
# Rerank all mentions (default backend: Claude Agent SDK)
python research/scripts/agentic_reranker/run_reranking.py \
    --input data/2026-02-16-run-output/merged_dict_gatortron_krissbert_linked_enriched.csv

# Rerank with Anthropic API
python research/scripts/agentic_reranker/run_reranking.py \
    --input data/2026-02-16-run-output/merged_dict_gatortron_krissbert_linked_enriched.csv \
    --backend anthropic --concurrency 10 \
    --context-window-chars 120 \
    --system-prompt-max-chars 20000

# Rerank first 100 mentions
python research/scripts/agentic_reranker/run_reranking.py \
    --input data/2026-02-16-run-output/merged_dict_gatortron_krissbert_linked_enriched.csv \
    --max-rerankings 100 --backend anthropic

# Resume from row 500
python research/scripts/agentic_reranker/run_reranking.py \
    --input data/2026-02-16-run-output/merged_dict_gatortron_krissbert_linked_enriched.csv \
    --start-row 500 --batch-size 200

# Use learned policies and custom prompt templates
python research/scripts/agentic_reranker/run_reranking.py \
    --input data/2026-02-16-run-output/merged_dict_gatortron_krissbert_linked_enriched.csv \
    --backend anthropic \
    --policies research/results/reranked/tuning_policies.json \
    --prompts-dir research/scripts/agentic_reranker/prompts
```

### Experiments with Evaluation (Unified)

```bash
# Run 500-mention experiment with Anthropic API
python research/scripts/agentic_reranker/run_experiment.py \
    --n 500 --backend anthropic --concurrency 10

# Run with explicit input/gold paths and custom output tag
python research/scripts/agentic_reranker/run_experiment.py \
    --input research/results/reranked/test_predictions_enriched_subset.csv \
    --gold data/test-set-gold-annotations/test_annotations_cleaned.csv \
    --n 200 --backend anthropic --model claude-sonnet-4-20250514 \
    --experiment-name sonnet4_200_baseline

# Optional: force a shared baseline predictions file across runs
python research/scripts/agentic_reranker/run_experiment.py \
    --n 200 --backend anthropic \
    --original-predictions research/results/reranked/shared_original_predictions_eval.csv

# Conservative guardrails (recommended)
# - block drop actions
# - only keep top-1 changes when original top score <= 0.986
python research/scripts/agentic_reranker/run_experiment.py \
    --n 500 --backend anthropic --concurrency 10 \
    --max-original-score-for-top1-change 0.986

# Run with Opus + thinking via Claude Agent SDK (outside Claude Code)
uv run python research/scripts/agentic_reranker/run_sdk_experiment.py \
    --n 50 --model opus --thinking-budget 10000 --concurrency 3
```

### Experiment Suites (Agentic)

Use suite configs to run multiple **agentic** experiments with one command:

```bash
# Preview suite without API calls
uv run python research/scripts/agentic_reranker/run_experiment_suite.py --dry-run

# Execute suite
uv run python research/scripts/agentic_reranker/run_experiment_suite.py \
    --suite research/scripts/agentic_reranker/experiment_suites/agentic_core_suite.json
```

Outputs:
- Per-experiment reranked CSV / merged predictions / metrics JSON (same as `run_experiment.py`)
- Suite-level summary JSON + CSV with comparable deltas and cost
- Baseline `original_predictions_eval.csv` is reused per input file by default (avoids rebuilding it for every experiment)

### End-to-End Test

```bash
# Quick test on 5 mentions
python research/scripts/agentic_reranker/e2e_test.py \
    --n 5 --backend anthropic --concurrency 3
```

### Evaluation Diff

```bash
# Compare before vs after reranking
python research/scripts/agentic_reranker/eval_diff.py \
    --before original_predictions.csv \
    --after reranked_predictions.csv \
    --gold data/test-set-gold-annotations/test_annotations_cleaned.csv \
    --output diff_report.json
```

### Strategy Search (Generalized, 5k+)

Use offline replay to optimize post-rerank guardrails over large sets without extra API spend.

```bash
uv run python research/scripts/agentic_reranker/search_strategies.py \
    --original-predictions research/results/reranked/original_predictions_eval.csv \
    --reranked-only research/results/reranked/exp_5000_offset0_reranked_only.csv \
    --gold data/test-set-gold-annotations/test_annotations_cleaned.csv \
    --output-csv research/results/reranked/exp_5000_offset0_strategy_search.csv \
    --output-json research/results/reranked/exp_5000_offset0_strategy_search.json \
    --holdout-ratio 0.4 \
    --seed 42
```

This searches a grid of strategy parameters and reports train/holdout/full deltas for Recall@1 and MRR.

### Instruction Tuning (Policy Extraction)

```bash
python research/scripts/agentic_reranker/run_instruction_tuning.py \
    --predictions data/2026-02-16-run-output/merged_dict_gatortron_krissbert_linked_enriched.csv \
    --gold data/test-set-gold-annotations/test_annotations_cleaned.csv \
    --n 200 --backend anthropic --concurrency 10 \
    --output-insights research/results/reranked/tuning_insights_raw.jsonl \
    --output-policies research/results/reranked/tuning_policies.json

# Disable cache for a fully fresh run
python research/scripts/agentic_reranker/run_instruction_tuning.py \
    --n 200 --backend anthropic --no-cache
```

## Local Caching

Local cache is enabled by default in the CLI runners (`run_reranking.py`, `run_experiment.py`, `run_sdk_experiment.py`, `run_instruction_tuning.py`) to avoid repeating identical model calls.

- Reranking cache: `research/results/reranked/cache/rerank`
- Instruction tuning cache: `research/results/reranked/cache/instruction_tuning`
- Disable tuning cache with `--no-cache`

## Post-Rerank Guardrails

To improve precision of reranking changes (and avoid expensive bad changes), runners support:

- `--max-original-score-for-top1-change` (default: `0.986`)
- `--max-top1-gap-for-change` (default: disabled; enable for ambiguity-only flips)
- `--allow-drop-action` (default: blocked unless explicitly enabled)
- `--min-confidence-for-top1-change` (default: `high`)
- `--apply-non-top1-reorders` (default: disabled)

This keeps the original prediction when the embedding model is already very confident.

## Output Format

The reranked output CSV is compatible with `eval_topk.py` and includes:

| Column | Description |
|--------|-------------|
| `note_id`, `start`, `end`, `mention` | Span keys |
| `concept_id` | Reranked top-1 concept |
| `concept_candidates` | Pipe-delimited reranked ordering |
| `score` | Original top embedding score |
| `original_concept_id` | Pre-reranking top-1 |
| `original_concept_candidates` | Pre-reranking ordering |
| `original_top1_score`, `original_top2_score`, `original_top1_gap` | Original score diagnostics |
| `was_reranked` | Whether this mention was reranked |
| `rerank_changed_top1` | Whether reranking changed the top-1 |
| `rerank_changed_any` | Whether reranking changed top-1 or span boundaries |
| `rerank_confidence` | Agent confidence (high/medium/low) |
| `rerank_reasoning` | Agent reasoning text |
| `rerank_turns_used` | Number of agent turns |
| `rerank_tools_called` | Tools called during reranking |

## Evaluation Metrics

The experiment scripts compute:

- **Recall@K** (K=1, 5, 10, 20) and **MRR** via `eval_diff.py`
- **Precision/Recall/F1@1** via `run_experiment.py`
- **Macro IoU**, **Linking Accuracy**, **Combined Metrics** (TP_full, span_match_wrong_concept) via `run_experiment.py` using `report_utils.py`

## Tests

```bash
# Unit tests (no API calls)
uv run pytest tdds/test_agentic_reranker.py -v
```
