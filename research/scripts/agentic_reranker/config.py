"""Configuration for the Agentic Reranker."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class RerankerConfig:
    """Centralizes all configuration for the agentic reranker.

    Model resolution order (for API backends):
        1. Explicit `model` parameter
        2. Backend-specific env var (ANTHROPIC_MODEL, GEMINI_MODEL, etc.)
        3. Hardcoded default in verification agent

    The reranker always reranks whatever candidates it receives.
    Filtering decisions (which mentions to rerank) belong in the runner script.
    """

    model: Optional[str] = None
    """LLM model name. If None, falls back to backend model env var, then backend default."""

    backend: str = "anthropic"
    """LLM backend: anthropic, ollama, nvidia, openai, or gemini."""

    max_turns: int = 10
    """Maximum agent loop turns before fallback to original ordering."""

    top_k: int = 5
    """Number of candidates to present to the agent."""

    context_window_chars: int = 120
    """Characters of left/right context around the mention to include in prompts."""

    system_prompt_max_chars: int = 20000
    """Maximum system prompt length in characters (cost-control guardrail)."""

    concurrency: int = 5
    """Maximum parallel API calls for batch reranking."""

    max_tokens: int = 4096
    """Maximum output tokens per API call."""

    thinking_budget: int = 0
    """Extended thinking token budget. 0 = disabled.
    When > 0, enables Claude's extended thinking with this budget.
    The thinking budget counts against max_tokens, so max_tokens must be
    larger than thinking_budget (the API requires max_tokens > thinking_budget).
    """

    guidelines_dir: Optional[Path] = None
    """Override path to annotation guidelines directory."""

    prompts_dir: Optional[Path] = None
    """Override path to prompt templates directory."""

    policies_path: Optional[Path] = None
    """Path to policies JSON file from instruction tuning."""

    output_dir: Optional[Path] = None
    """Output directory for results."""

    autosave_interval: int = 100
    """Checkpoint frequency (save every N rerankings)."""

    enable_cache: bool = False
    """Enable local file-backed cache for reranking outputs."""

    cache_dir: Optional[Path] = None
    """Override cache directory (defaults to research/results/reranked/cache/rerank)."""

    request_retries: int = 3
    """Retries for transient API/network errors before falling back to original ranking."""

    def resolve_model(self, backend_default: str) -> str:
        """Resolve the model name with fallback chain.

        Priority: explicit model > backend env var > backend default.
        """
        if self.model:
            return self.model

        backend_model_env = {
            "anthropic": "ANTHROPIC_MODEL",
            "gemini": "GEMINI_MODEL",
            "openai": "OPENAI_MODEL",
            "nvidia": "NVIDIA_MODEL",
            "ollama": "OLLAMA_MODEL",
        }.get(self.backend)
        if backend_model_env:
            env_model = os.environ.get(backend_model_env)
            if env_model:
                return env_model

        return backend_default
