"""
Agentic Reranker: LLM-based candidate reranking for SNOMED CT entity linking.

Takes top-k candidates from Stage 2 (with pre-computed enrichment data from the CSV:
FSNs, synonyms, definitions, parents, relationships) and produces a reranked ordering
using LLM reasoning informed by annotation guidelines and clinical context.

DESIGN DECISION: All candidate information is embedded directly in the prompt from
the Stage 2 enriched CSV. No external SNOMED tools are needed. The only tool is
submit_reranking. This means the agent completes in 1 turn (analyze + submit),
dramatically reducing API calls and latency.

The tool supports three actions:
- rerank (default): reorder candidates
- drop: remove prediction entirely (not a real entity)
- modify_span: correct span boundaries + rerank

See tdds/RERANKER_DESIGN_NOTES.md for rationale.

Reuses the LLM backend hierarchy from the verification agent.
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

import sys
from pathlib import Path

# Add parent directory to path for imports
SCRIPTS_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(SCRIPTS_DIR))
PROJECT_ROOT = SCRIPTS_DIR.parent.parent

from concept_id_verification_agent.agent import (
    LLMBackend,
    AnthropicBackend,
    OllamaBackend,
    NVIDIABackend,
    OpenAIBackend,
    GeminiBackend,
    extract_context,
    convert_tools_to_openai_format,
    DEFAULT_MODEL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_NVIDIA_MODEL,
    DEFAULT_OPENAI_MODEL,
    DEFAULT_GEMINI_MODEL,
    MAX_TURNS,
    DEFAULT_TOPK,
)

from .config import RerankerConfig
from .tools import RERANKING_TOOL_DEFINITIONS, get_reranking_tool_handlers
from .guidelines import load_annotation_guidelines
from .prompts import load_prompt_template
from .local_cache import LocalJsonCache, hash_key


# ============================================================================
# DATA CLASSES
# ============================================================================


@dataclass
class RerankingInput:
    """Input for candidate reranking.

    Each candidate dict MUST contain at minimum:
        - concept_id: str (SNOMED concept ID)
        - score: float (embedding similarity score)
        - fsn: str (Fully Specified Name)
        - semantic_tag: str (e.g. "procedure", "finding")

    Each candidate dict SHOULD contain (from enriched CSV):
        - synonyms: list[str] (alternative terms)
        - definition: str (SNOMED text definition, may be empty)
        - parents: list[dict] with keys {concept_id, term}
        - relationships: list[str] (defining relationships)

    If enrichment fields are missing, the agent will still work but with
    less information for reranking decisions. A warning will be printed.
    """

    mention: str
    candidates: list[dict]
    note_id: str
    note_text: str
    start: int
    end: int
    left_context: Optional[str] = None
    right_context: Optional[str] = None
    entity_type: Optional[str] = None
    top_k: int = DEFAULT_TOPK


@dataclass
class RerankingResult:
    """Result of candidate reranking."""

    ranked_concept_ids: list[str]
    confidence: Optional[str] = None  # high, medium, low
    reasoning: Optional[str] = None
    turns_used: int = 0
    tools_called: list[str] = field(default_factory=list)
    original_top1: Optional[str] = None
    reranked_top1: Optional[str] = None
    changed: bool = False
    action: str = "rerank"  # "rerank" | "drop" | "modify_span"
    dropped: bool = False
    drop_reason: Optional[str] = None
    modified_span: Optional[dict] = None  # {new_start, new_end, new_mention_text}
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0


# ============================================================================
# CANDIDATE FORMATTING
# ============================================================================


def format_enriched_candidates(candidates: list[dict], limit: int = 5) -> str:
    """Format candidates with full enrichment data for the prompt.

    Includes FSN, semantic tag, score, synonyms, definition, parents,
    and defining relationships for each candidate.

    Args:
        candidates: List of candidate dicts with enrichment data.
        limit: Maximum number of candidates to include.

    Returns:
        Formatted string for inclusion in the prompt.

    Raises:
        ValueError: If any candidate is missing required fields (concept_id, fsn).
    """
    lines = []
    missing_enrichment = []

    for i, c in enumerate(candidates[:limit], 1):
        cid = c.get("concept_id")
        fsn = c.get("fsn") or c.get("term")
        score = c.get("score", 0)
        sem_tag = c.get("semantic_tag", "")

        # Validate required fields
        if not cid:
            raise ValueError(
                f"Candidate {i} is missing 'concept_id'. "
                f"Each candidate must have a concept_id. Got: {c}"
            )
        if not fsn or fsn == "nan":
            raise ValueError(
                f"Candidate {i} (concept_id={cid}) is missing 'fsn' (Fully Specified Name). "
                f"The enriched CSV must include candidate_fsns. Got: {c}"
            )

        lines.append(f"### Candidate {i}: {fsn}")
        lines.append(f"- **Concept ID**: {cid}")
        lines.append(f"- **Embedding Score**: {score:.4f}")
        if sem_tag and sem_tag != "nan":
            lines.append(f"- **Semantic Tag**: ({sem_tag})")

        # Synonyms
        synonyms = c.get("synonyms", [])
        if synonyms:
            syn_str = ", ".join(synonyms[:10])  # Cap at 10 to save tokens
            lines.append(f"- **Synonyms**: {syn_str}")
        else:
            missing_enrichment.append(f"candidate {i} ({cid}): missing synonyms")

        # Definition
        definition = c.get("definition", "")
        if definition and definition != "nan" and definition.strip():
            # Truncate very long definitions
            if len(definition) > 300:
                definition = definition[:300] + "..."
            lines.append(f"- **Definition**: {definition}")

        # Parents
        parents = c.get("parents", [])
        if parents:
            parent_strs = []
            for p in parents[:5]:  # Cap at 5 parents
                if isinstance(p, dict):
                    parent_strs.append(f"{p.get('term', '?')} ({p.get('concept_id', '?')})")
                else:
                    parent_strs.append(str(p))
            lines.append(f"- **Parent Concepts**: {'; '.join(parent_strs)}")
        else:
            missing_enrichment.append(f"candidate {i} ({cid}): missing parents")

        # Defining relationships
        relationships = c.get("relationships", [])
        if relationships:
            rel_strs = [str(r) for r in relationships[:8]]  # Cap at 8
            lines.append(f"- **Defining Relationships**: {'; '.join(rel_strs)}")

        lines.append("")

    if missing_enrichment:
        # Print warning but don't fail - agent can still work with partial data
        import sys as _sys
        print(
            f"WARNING: Some candidates have missing enrichment data. "
            f"Reranking will proceed but may be less accurate.\n"
            f"  Missing: {'; '.join(missing_enrichment[:5])}",
            file=_sys.stderr,
        )

    return "\n".join(lines)


# ============================================================================
# SYSTEM PROMPT
# ============================================================================


def _load_policies_text(policies_path: Optional[Path]) -> str:
    """Load policies from JSON file and format as markdown for the system prompt."""
    if not policies_path or not policies_path.exists():
        return ""

    try:
        data = json.loads(policies_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return ""

    policies = data.get("policies", [])
    if not policies:
        return ""

    lines = ["## Learned Policies (from instruction tuning)", ""]
    lines.append("Apply these high-priority rules when ranking candidates:")
    lines.append("")
    for p in policies[:40]:
        pid = p.get("id", "?")
        category = p.get("category", "other")
        rule = p.get("rule", "")
        lines.append(f"- [{pid}/{category}] {rule}")

    return "\n".join(lines)


def _densify_guidelines_text(text: str) -> str:
    """Compress guideline text into directive-dense lines for prompt efficiency."""
    if not text:
        return text

    seen: set[str] = set()
    out: list[str] = []
    in_code = False
    keep_next_after_heading = 0

    for raw in text.splitlines():
        line = " ".join(raw.strip().split())
        if not line:
            continue

        if line.startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        if line.startswith("|"):
            continue

        if line.startswith("#"):
            heading = f"## {line.lstrip('#').strip()}"
            if heading and heading not in seen:
                out.append(heading)
                seen.add(heading)
            keep_next_after_heading = 1
            continue

        if keep_next_after_heading > 0:
            if line not in seen:
                out.append(line)
                seen.add(line)
            keep_next_after_heading -= 1
            continue

        is_bullet = line.startswith(("- ", "* ")) or re.match(r"^\d+\.", line) is not None
        has_mapping = "->" in line

        if is_bullet or has_mapping:
            if line not in seen:
                out.append(line)
                seen.add(line)

    dense = "\n".join(out).strip()
    return dense or text


def build_system_prompt(
    guidelines_dir: Optional[Path] = None,
    prompts_dir: Optional[Path] = None,
    policies_path: Optional[Path] = None,
    max_chars: int = 20000,
) -> str:
    """Build the system prompt with baked-in annotation guidelines and policies.

    Args:
        guidelines_dir: Override path to annotation guidelines directory.
        prompts_dir: Override path to prompt templates directory.
        policies_path: Path to policies JSON from instruction tuning.
        max_chars: Maximum final system prompt length in characters.

    Returns:
        Formatted system prompt string.
    """
    guidelines_text = _densify_guidelines_text(
        load_annotation_guidelines(guidelines_dir)
    )
    policies_text = _load_policies_text(policies_path)

    template = load_prompt_template("system_prompt", prompts_dir=prompts_dir)
    base_prompt = template.format(
        guidelines_text="",
        policies_text=policies_text,
    )

    guidelines_budget = max(0, max_chars - len(base_prompt))
    if len(guidelines_text) > guidelines_budget:
        trunc_notice = (
            "\n\n[Guidelines truncated for prompt size/cost control; "
            "prioritize explicit rules and learned policies above.]"
        )
        keep = max(0, guidelines_budget - len(trunc_notice))
        guidelines_text = guidelines_text[:keep] + trunc_notice

    prompt = template.format(
        guidelines_text=guidelines_text,
        policies_text=policies_text,
    )

    if len(prompt) > max_chars:
        # Defensive fallback: ensure hard cap even if policies push prompt over budget.
        prompt = prompt[:max_chars]

    return prompt


def _load_user_prompt_template(prompts_dir: Optional[Path] = None) -> str:
    """Load the user prompt template from file."""
    return load_prompt_template("user_prompt", prompts_dir=prompts_dir)


# ============================================================================
# RERANKING AGENT
# ============================================================================


class RerankingAgent:
    """LLM-based agent for reranking SNOMED candidate concepts.

    Supports two backend modes:
    - API backends (anthropic, ollama, nvidia, openai, gemini): uses LLMBackend + manual agent loop
    - claude_code_sdk: uses Claude Code SDK with local subscription (no API key needed)

    Uses a single tool (submit_reranking) since all candidate data is
    embedded in the prompt from the enriched Stage 2 CSV.
    """

    def __init__(self, config: Optional[RerankerConfig] = None):
        self.config = config or RerankerConfig()
        self.tool_handlers = get_reranking_tool_handlers()

        backend = self.config.backend
        self.use_sdk = backend == "claude_code_sdk"

        if self.use_sdk:
            # SDK mode: model resolved from config, no LLMBackend needed
            self.model = self.config.model or "sonnet"
            self.backend = None
        else:
            # API mode: resolve model with fallback chain
            if backend == "ollama":
                default_model = DEFAULT_OLLAMA_MODEL
            elif backend == "nvidia":
                default_model = DEFAULT_NVIDIA_MODEL
            elif backend == "openai":
                default_model = DEFAULT_OPENAI_MODEL
            elif backend == "gemini":
                default_model = DEFAULT_GEMINI_MODEL
            else:
                default_model = DEFAULT_MODEL

            self.model = self.config.resolve_model(default_model)

            # Initialize backend with full config
            if backend == "anthropic":
                self.backend: LLMBackend = AnthropicBackend(
                    model=self.model,
                    max_tokens=self.config.max_tokens,
                    thinking_budget=self.config.thinking_budget,
                )
            elif backend == "ollama":
                self.backend = OllamaBackend(model=self.model)
            elif backend == "nvidia":
                self.backend = NVIDIABackend(model=self.model)
            elif backend == "openai":
                self.backend = OpenAIBackend(model=self.model)
            elif backend == "gemini":
                self.backend = GeminiBackend(model=self.model)
            else:
                raise ValueError(
                    f"Unknown backend: {backend}. "
                    "Use 'anthropic', 'ollama', 'nvidia', 'openai', 'gemini', or 'claude_code_sdk'"
                )

        # Build system prompt with guidelines and policies
        self.system_prompt = build_system_prompt(
            guidelines_dir=self.config.guidelines_dir,
            prompts_dir=self.config.prompts_dir,
            policies_path=self.config.policies_path,
            max_chars=self.config.system_prompt_max_chars,
        )

        # Load user prompt template
        self._user_prompt_template = _load_user_prompt_template(
            prompts_dir=self.config.prompts_dir,
        )

        self.cache: Optional[LocalJsonCache] = None
        if self.config.enable_cache:
            cache_root = self.config.cache_dir or (
                PROJECT_ROOT / "research" / "results" / "reranked" / "cache" / "rerank"
            )
            self.cache = LocalJsonCache(cache_root)

    def rerank_sync(self, input_data: RerankingInput) -> RerankingResult:
        """Synchronous reranking (for simple use cases)."""
        return asyncio.run(self.rerank(input_data))

    async def rerank(self, input_data: RerankingInput) -> RerankingResult:
        """Rerank candidates using the appropriate backend.

        Routes to SDK-based or API-based reranking depending on config.backend.
        """
        cache_key: Optional[str] = None
        if self.cache is not None:
            cache_key = self._build_cache_key(input_data)
            cached = self.cache.get(cache_key)
            if cached and isinstance(cached.get("result"), dict):
                cached_result = _result_from_cache_payload(cached["result"])
                if cached_result is not None:
                    return cached_result

        if self.use_sdk:
            result = await self._rerank_with_sdk(input_data)
        else:
            result = await self._rerank_with_api(input_data)

        if self.cache is not None and cache_key is not None:
            self.cache.set(cache_key, {"result": asdict(result)})
        return result

    def _build_cache_key(self, input_data: RerankingInput) -> str:
        """Build deterministic cache key for a reranking request."""
        left_ctx, right_ctx = self._resolve_context(input_data)
        payload = {
            "version": 2,
            "backend": self.config.backend,
            "model": self.model,
            "max_turns": self.config.max_turns,
            "max_tokens": self.config.max_tokens,
            "thinking_budget": self.config.thinking_budget,
            "context_window_chars": self.config.context_window_chars,
            "system_prompt": self.system_prompt,
            "user_prompt_template": self._user_prompt_template,
            "input": {
                "mention": input_data.mention,
                "note_id": input_data.note_id,
                "start": input_data.start,
                "end": input_data.end,
                "left_context": left_ctx,
                "right_context": right_ctx,
                "entity_type": input_data.entity_type,
                "top_k": input_data.top_k,
                "candidates": input_data.candidates[: input_data.top_k],
            },
        }
        return hash_key(payload)

    def _resolve_context(self, input_data: RerankingInput) -> tuple[str, str]:
        """Resolve mention context (precomputed or extracted from note text)."""
        if input_data.left_context is not None and input_data.right_context is not None:
            return (
                " ".join(input_data.left_context.split()),
                " ".join(input_data.right_context.split()),
            )

        return extract_context(
            input_data.note_text,
            input_data.start,
            input_data.end,
            window=self.config.context_window_chars,
        )

    async def _rerank_with_sdk(self, input_data: RerankingInput) -> RerankingResult:
        """Rerank using Claude Code SDK (local subscription, no API key).

        The SDK handles the agentic loop. We register submit_reranking as
        an MCP tool and capture the result when Claude calls it.
        """
        from claude_agent_sdk import (
            ClaudeAgentOptions,
            ClaudeSDKClient,
            AssistantMessage,
            ResultMessage,
            TextBlock,
            ToolUseBlock,
            tool as sdk_tool,
            create_sdk_mcp_server,
        )  # pip package: claude-agent-sdk, import: claude_agent_sdk

        _validate_input(input_data)

        original_ids = [
            c["concept_id"]
            for c in input_data.candidates[: input_data.top_k]
            if c.get("concept_id")
        ]
        original_top1 = original_ids[0] if original_ids else None

        # Build user message
        left_ctx, right_ctx = self._resolve_context(input_data)
        candidates_text = format_enriched_candidates(
            input_data.candidates, limit=input_data.top_k
        )
        user_message = self._user_prompt_template.format(
            mention=input_data.mention,
            note_id=input_data.note_id,
            start=input_data.start,
            end=input_data.end,
            entity_type=input_data.entity_type or "Unknown",
            candidates_text=candidates_text,
            left_context=left_ctx,
            right_context=right_ctx,
            n_candidates=min(input_data.top_k, len(input_data.candidates)),
        )

        # Capture result from tool call
        result_holder: dict[str, Any] = {}

        @sdk_tool(
            "submit_reranking",
            "Submit the final reranked ordering of SNOMED candidate concepts.",
            {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["rerank", "drop", "modify_span"],
                    },
                    "ranked_concept_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Concept IDs ordered best to worst.",
                    },
                    "confidence": {
                        "type": "string",
                        "enum": ["high", "medium", "low"],
                        "description": "Confidence in the decision.",
                    },
                    "reasoning": {
                        "type": "string",
                        "description": "Brief explanation of the decision.",
                    },
                    "modified_span": {
                        "type": "object",
                        "properties": {
                            "new_start": {"type": "integer"},
                            "new_end": {"type": "integer"},
                            "new_mention_text": {"type": "string"},
                        },
                        "required": ["new_start", "new_end", "new_mention_text"],
                    },
                    "drop_reason": {
                        "type": "string",
                        "enum": [
                            "not_a_clinical_entity",
                            "span_detection_error",
                            "duplicate_annotation",
                            "other",
                        ],
                    },
                },
                "required": ["action", "confidence", "reasoning"],
            },
        )
        async def submit_reranking_handler(args: dict[str, Any]) -> dict[str, Any]:
            result_holder.update(args)
            return {
                "content": [{"type": "text", "text": "Decision submitted successfully."}]
            }

        reranker_server = create_sdk_mcp_server(
            name="reranker",
            version="1.0.0",
            tools=[submit_reranking_handler],
        )

        # Build SDK options
        sdk_options: dict[str, Any] = dict(
            system_prompt=self.system_prompt,
            model=self.model,
            mcp_servers={"reranker": reranker_server},
            allowed_tools=["mcp__reranker__submit_reranking"],
            permission_mode="bypassPermissions",
            max_turns=self.config.max_turns,
        )

        # Extended thinking
        if self.config.thinking_budget > 0:
            sdk_options["thinking"] = {
                "type": "enabled",
                "budget_tokens": self.config.thinking_budget,
            }

        options = ClaudeAgentOptions(**sdk_options)

        tools_called: list[str] = []
        turns = 0
        cost_usd = 0.0

        async with ClaudeSDKClient(options=options) as client:
            await client.query(user_message)

            async for msg in client.receive_response():
                if isinstance(msg, AssistantMessage):
                    turns += 1
                    for block in msg.content:
                        if isinstance(block, ToolUseBlock):
                            tools_called.append(block.name)
                elif isinstance(msg, ResultMessage):
                    if msg.total_cost_usd:
                        cost_usd = msg.total_cost_usd

        # Extract result
        if result_holder:
            return _build_result_from_tool_output(
                result_holder, original_ids, original_top1, turns, tools_called,
                input_data.note_text,
                estimated_cost_usd=cost_usd,
            )

        # Fallback: submit_reranking was never called
        return RerankingResult(
            ranked_concept_ids=original_ids,
            confidence="low",
            reasoning="SDK session ended without submit_reranking. Returning original ordering.",
            turns_used=turns,
            tools_called=tools_called,
            original_top1=original_top1,
            reranked_top1=original_top1,
            changed=False,
            estimated_cost_usd=cost_usd,
        )

    async def _rerank_with_api(self, input_data: RerankingInput) -> RerankingResult:
        """Rerank using API backend (Anthropic, Ollama, NVIDIA, OpenAI, Gemini).

        With enriched candidates in the prompt, this typically completes in
        1 turn (analyze + submit_reranking). The loop exists as a safety net
        for cases where the model doesn't call the tool on the first try.
        """
        # Validate input
        _validate_input(input_data)

        # Original candidate IDs for validation
        original_ids = [
            c["concept_id"]
            for c in input_data.candidates[: input_data.top_k]
            if c.get("concept_id")
        ]
        original_top1 = original_ids[0] if original_ids else None

        # Build user message with enriched candidates
        left_ctx, right_ctx = self._resolve_context(input_data)

        candidates_text = format_enriched_candidates(
            input_data.candidates, limit=input_data.top_k
        )

        user_message = self._user_prompt_template.format(
            mention=input_data.mention,
            note_id=input_data.note_id,
            start=input_data.start,
            end=input_data.end,
            entity_type=input_data.entity_type or "Unknown",
            candidates_text=candidates_text,
            left_context=left_ctx,
            right_context=right_ctx,
            n_candidates=min(input_data.top_k, len(input_data.candidates)),
        )

        messages: list[dict] = [{"role": "user", "content": user_message}]
        tools_called: list[str] = []
        max_turns = self.config.max_turns
        turns = 0
        total_input_tokens = 0
        total_output_tokens = 0
        total_estimated_cost_usd = 0.0

        # Agent loop (typically 1 turn with enriched data)
        while turns < max_turns:
            turns += 1

            stop_reason, content_blocks = await self.backend.chat(
                messages=messages,
                tools=RERANKING_TOOL_DEFINITIONS,
                system=self.system_prompt,
            )
            usage = _extract_backend_usage(self.backend)
            if usage:
                total_input_tokens += usage.get("input_tokens", 0)
                total_output_tokens += usage.get("output_tokens", 0)
                total_estimated_cost_usd += _estimate_anthropic_cost_usd(
                    model=self.model,
                    input_tokens=usage.get("input_tokens", 0),
                    output_tokens=usage.get("output_tokens", 0),
                    cache_creation_input_tokens=usage.get("cache_creation_input_tokens", 0),
                    cache_read_input_tokens=usage.get("cache_read_input_tokens", 0),
                )

            # Model ended without calling a tool - prompt it
            if stop_reason == "end_turn" and not any(
                b.get("type") == "tool_use" for b in content_blocks
            ):
                messages.append({"role": "assistant", "content": content_blocks})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "You MUST call `submit_reranking` now to complete this task. "
                            "Choose action='rerank' to reorder candidates, "
                            "action='drop' to remove a non-entity, or "
                            "action='modify_span' to fix span boundaries."
                        ),
                    }
                )
                continue

            # Process tool uses
            tool_results = []

            for block in content_blocks:
                if block.get("type") != "tool_use":
                    continue

                tool_name = block["name"]
                tool_input = block["input"]
                tool_id = block["id"]

                tools_called.append(tool_name)

                result = self.tool_handlers.execute(tool_name, tool_input)

                # Terminal tool: submit_reranking
                if tool_name == "submit_reranking":
                    if "error" in result:
                        # Validation error — feed back to agent
                        tool_results.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": tool_id,
                                "content": json.dumps(result, indent=2),
                            }
                        )
                        continue

                    return _build_result_from_tool_output(
                        result, original_ids, original_top1, turns, tools_called,
                        input_data.note_text,
                        input_tokens=total_input_tokens,
                        output_tokens=total_output_tokens,
                        estimated_cost_usd=total_estimated_cost_usd,
                    )

                # Non-terminal tool result (shouldn't happen with current setup)
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tool_id,
                        "content": json.dumps(result, indent=2),
                    }
                )

            # Continue conversation
            messages.append({"role": "assistant", "content": content_blocks})
            if tool_results:
                messages.append({"role": "user", "content": tool_results})

        # Max turns reached - return original ordering unchanged
        return RerankingResult(
            ranked_concept_ids=original_ids,
            confidence="low",
            reasoning=f"Max turns ({max_turns}) reached without submit_reranking. Returning original ordering.",
            turns_used=turns,
            tools_called=tools_called,
            original_top1=original_top1,
            reranked_top1=original_top1,
            changed=False,
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
            estimated_cost_usd=total_estimated_cost_usd,
        )

    async def rerank_batch(
        self,
        inputs: list[RerankingInput],
        concurrency: int = 5,
        progress_callback: Optional[callable] = None,
    ) -> list[RerankingResult]:
        """Rerank multiple mentions concurrently.

        Args:
            inputs: List of RerankingInput objects.
            concurrency: Maximum concurrent rerankings.
            progress_callback: Optional callback(completed, total).

        Returns:
            List of RerankingResult objects in same order as inputs.
        """
        semaphore = asyncio.Semaphore(concurrency)
        completed = 0

        async def rerank_with_semaphore(
            input_data: RerankingInput, index: int
        ) -> tuple[int, RerankingResult]:
            nonlocal completed
            async with semaphore:
                result: Optional[RerankingResult] = None
                last_error: Optional[Exception] = None

                for attempt in range(self.config.request_retries + 1):
                    try:
                        result = await self.rerank(input_data)
                        break
                    except Exception as exc:
                        last_error = exc
                        if not _is_retryable_error(exc):
                            break
                        if attempt >= self.config.request_retries:
                            break
                        backoff_s = min(2 ** attempt, 20)
                        import sys as _sys
                        print(
                            f"WARNING: transient rerank error for note_id={input_data.note_id} "
                            f"pos={input_data.start}-{input_data.end} "
                            f"(attempt {attempt + 1}/{self.config.request_retries + 1}): "
                            f"{exc.__class__.__name__}: {exc}. Retrying in {backoff_s}s.",
                            file=_sys.stderr,
                        )
                        await asyncio.sleep(backoff_s)

                if result is None:
                    import sys as _sys
                    print(
                        f"WARNING: rerank failed for note_id={input_data.note_id} "
                        f"pos={input_data.start}-{input_data.end}; "
                        f"returning original ranking. "
                        f"Last error: {last_error.__class__.__name__ if last_error else 'UnknownError'}",
                        file=_sys.stderr,
                    )
                    original_ids = [
                        c.get("concept_id")
                        for c in input_data.candidates[: input_data.top_k]
                        if c.get("concept_id")
                    ]
                    original_top1 = original_ids[0] if original_ids else None
                    result = RerankingResult(
                        ranked_concept_ids=original_ids,
                        confidence="low",
                        reasoning=(
                            "LLM call failed after retries; using original ordering."
                            if last_error is not None
                            else "LLM call failed; using original ordering."
                        ),
                        turns_used=0,
                        tools_called=[],
                        original_top1=original_top1,
                        reranked_top1=original_top1,
                        changed=False,
                        action="rerank",
                    )
                completed += 1
                if progress_callback:
                    progress_callback(completed, len(inputs))
                return index, result

        tasks = [
            rerank_with_semaphore(inp, i) for i, inp in enumerate(inputs)
        ]

        task_results = await asyncio.gather(*tasks)
        task_results.sort(key=lambda x: x[0])
        return [r[1] for r in task_results]


# ============================================================================
# HELPERS
# ============================================================================


def _build_result_from_tool_output(
    tool_output: dict[str, Any],
    original_ids: list[str],
    original_top1: Optional[str],
    turns: int,
    tools_called: list[str],
    note_text: str = "",
    input_tokens: int = 0,
    output_tokens: int = 0,
    estimated_cost_usd: float = 0.0,
) -> RerankingResult:
    """Build a RerankingResult from submit_reranking tool output.

    Handles all three actions: rerank, drop, modify_span.
    """
    action = tool_output.get("action", "rerank")

    if action == "drop":
        return RerankingResult(
            ranked_concept_ids=[],
            confidence=tool_output.get("confidence"),
            reasoning=tool_output.get("reasoning"),
            turns_used=turns,
            tools_called=tools_called,
            original_top1=original_top1,
            reranked_top1=None,
            changed=True,
            action="drop",
            dropped=True,
            drop_reason=tool_output.get("drop_reason"),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            estimated_cost_usd=estimated_cost_usd,
        )

    elif action == "modify_span":
        ranked_ids = tool_output.get("ranked_concept_ids", [])
        ranked_ids = _validate_ranking(ranked_ids, original_ids)
        reranked_top1 = ranked_ids[0] if ranked_ids else original_top1

        modified_span_raw = tool_output.get("modified_span")
        modified_span = modified_span_raw if isinstance(modified_span_raw, dict) else None
        # Validate span payload and ensure span text matches note_text if available.
        if modified_span is not None and note_text:
            try:
                ns = int(modified_span.get("new_start", 0))
                ne = int(modified_span.get("new_end", 0))
            except (TypeError, ValueError):
                ns, ne = -1, -1
            claimed_text = str(modified_span.get("new_mention_text", ""))
            if ns < 0 or ne <= ns or ne > len(note_text):
                import sys as _sys
                print(
                    "WARNING: modify_span bounds invalid; dropping span edit. "
                    f"new_start={modified_span.get('new_start')}, "
                    f"new_end={modified_span.get('new_end')}, "
                    f"note_len={len(note_text)}",
                    file=_sys.stderr,
                )
                modified_span = None
            else:
                expected_text = note_text[ns:ne]
                if expected_text != claimed_text:
                    import sys as _sys
                    print(
                        "WARNING: modify_span text mismatch; dropping span edit: "
                        f"note_text[{ns}:{ne}]={expected_text!r} != "
                        f"new_mention_text={claimed_text!r}",
                        file=_sys.stderr,
                    )
                    modified_span = None
        elif modified_span_raw is not None and not isinstance(modified_span_raw, dict):
            import sys as _sys
            print(
                f"WARNING: modify_span payload had unexpected type "
                f"{type(modified_span_raw).__name__}; ignoring span edit.",
                file=_sys.stderr,
            )

        return RerankingResult(
            ranked_concept_ids=ranked_ids,
            confidence=tool_output.get("confidence"),
            reasoning=tool_output.get("reasoning"),
            turns_used=turns,
            tools_called=tools_called,
            original_top1=original_top1,
            reranked_top1=reranked_top1,
            changed=reranked_top1 != original_top1 or modified_span is not None,
            action="modify_span",
            modified_span=modified_span,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            estimated_cost_usd=estimated_cost_usd,
        )

    else:
        # Default: rerank
        ranked_ids = tool_output.get("ranked_concept_ids", [])
        ranked_ids = _validate_ranking(ranked_ids, original_ids)
        reranked_top1 = ranked_ids[0] if ranked_ids else original_top1

        return RerankingResult(
            ranked_concept_ids=ranked_ids,
            confidence=tool_output.get("confidence"),
            reasoning=tool_output.get("reasoning"),
            turns_used=turns,
            tools_called=tools_called,
            original_top1=original_top1,
            reranked_top1=reranked_top1,
            changed=reranked_top1 != original_top1,
            action="rerank",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            estimated_cost_usd=estimated_cost_usd,
        )


def _validate_input(input_data: RerankingInput) -> None:
    """Validate that the input has all required data for reranking.

    Raises clear error messages for missing or malformed inputs.
    """
    if not input_data.mention or not input_data.mention.strip():
        raise ValueError(
            "RerankingInput.mention is empty. "
            "Each mention must have non-empty text to rerank."
        )

    if not input_data.candidates:
        raise ValueError(
            f"RerankingInput.candidates is empty for mention '{input_data.mention}' "
            f"(note_id={input_data.note_id}, pos={input_data.start}-{input_data.end}). "
            "Cannot rerank without candidate concepts."
        )

    has_note_text = bool(input_data.note_text and input_data.note_text.strip())
    has_precomputed_context = (
        input_data.left_context is not None and input_data.right_context is not None
    )

    if not has_note_text and not has_precomputed_context:
        raise ValueError(
            f"RerankingInput.note_text is empty for mention '{input_data.mention}' "
            f"(note_id={input_data.note_id}). "
            "Provide note_text, or provide both left_context and right_context."
        )

    # Check each candidate has minimum required fields
    for i, c in enumerate(input_data.candidates[: input_data.top_k]):
        if not c.get("concept_id"):
            raise ValueError(
                f"Candidate {i+1} for mention '{input_data.mention}' is missing 'concept_id'. "
                f"Each candidate must have a SNOMED concept ID. Got: {c}"
            )
        fsn = c.get("fsn") or c.get("term")
        if not fsn or fsn == "nan":
            raise ValueError(
                f"Candidate {i+1} (concept_id={c.get('concept_id')}) for mention "
                f"'{input_data.mention}' is missing 'fsn' (Fully Specified Name). "
                f"The enriched CSV must include the candidate_fsns column. "
                f"Check that the input CSV has this column and it's not empty for this row."
            )

    # Warn about missing enrichment (not an error, but helpful)
    missing = []
    for i, c in enumerate(input_data.candidates[: input_data.top_k]):
        if not c.get("synonyms"):
            missing.append(f"candidate {i+1} ({c.get('concept_id')}): no synonyms")
        if not c.get("parents"):
            missing.append(f"candidate {i+1} ({c.get('concept_id')}): no parents")

    if missing:
        import sys as _sys
        print(
            f"INFO: Some enrichment data missing for mention '{input_data.mention}' "
            f"(note_id={input_data.note_id}). Agent will work with available data.\n"
            f"  {'; '.join(missing[:5])}"
            + (f" ... and {len(missing)-5} more" if len(missing) > 5 else ""),
            file=_sys.stderr,
        )


def _validate_ranking(
    ranked_ids: list[str], original_ids: list[str]
) -> list[str]:
    """Validate and fix the agent's ranking.

    - If agent omits candidates from original list, append them at end.
    - New concepts (not in original) are kept at whatever position the agent placed them.
    """
    seen = set(ranked_ids)
    for oid in original_ids:
        if oid not in seen:
            ranked_ids.append(oid)

    return ranked_ids


def _result_from_cache_payload(payload: dict[str, Any]) -> Optional[RerankingResult]:
    """Parse cached payload into RerankingResult; return None if malformed."""
    try:
        return RerankingResult(
            ranked_concept_ids=list(payload.get("ranked_concept_ids", [])),
            confidence=payload.get("confidence"),
            reasoning=payload.get("reasoning"),
            turns_used=int(payload.get("turns_used", 0)),
            tools_called=list(payload.get("tools_called", [])),
            original_top1=payload.get("original_top1"),
            reranked_top1=payload.get("reranked_top1"),
            changed=bool(payload.get("changed", False)),
            action=str(payload.get("action", "rerank")),
            dropped=bool(payload.get("dropped", False)),
            drop_reason=payload.get("drop_reason"),
            modified_span=payload.get("modified_span"),
            input_tokens=int(payload.get("input_tokens", 0) or 0),
            output_tokens=int(payload.get("output_tokens", 0) or 0),
            estimated_cost_usd=float(payload.get("estimated_cost_usd", 0.0) or 0.0),
        )
    except (TypeError, ValueError):
        return None


def _extract_backend_usage(backend: Any) -> dict[str, int]:
    """Extract per-request token usage from backend when available."""
    usage = getattr(backend, "last_usage", None)
    if not isinstance(usage, dict):
        return {}
    return {
        "input_tokens": int(usage.get("input_tokens", 0) or 0),
        "output_tokens": int(usage.get("output_tokens", 0) or 0),
        "cache_creation_input_tokens": int(
            usage.get("cache_creation_input_tokens", 0) or 0
        ),
        "cache_read_input_tokens": int(
            usage.get("cache_read_input_tokens", 0) or 0
        ),
    }


def _estimate_anthropic_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cache_creation_input_tokens: int = 0,
    cache_read_input_tokens: int = 0,
) -> float:
    """Estimate Anthropic API cost from token usage.

    Pricing defaults are conservative approximations for Sonnet-class models.
    """
    model_l = (model or "").lower()

    # USD per 1M tokens (approximate defaults)
    in_rate = 3.0
    out_rate = 15.0
    cache_create_rate = in_rate * 1.25
    cache_read_rate = in_rate * 0.10

    if "haiku" in model_l:
        in_rate = 0.8
        out_rate = 4.0
        cache_create_rate = in_rate * 1.25
        cache_read_rate = in_rate * 0.10
    elif "opus" in model_l:
        in_rate = 15.0
        out_rate = 75.0
        cache_create_rate = in_rate * 1.25
        cache_read_rate = in_rate * 0.10

    total = (
        (input_tokens / 1_000_000) * in_rate
        + (output_tokens / 1_000_000) * out_rate
        + (cache_creation_input_tokens / 1_000_000) * cache_create_rate
        + (cache_read_input_tokens / 1_000_000) * cache_read_rate
    )
    return float(total)


def _is_retryable_error(exc: Exception) -> bool:
    """Heuristic classification for transient backend failures."""
    name = exc.__class__.__name__
    retryable_names = {
        "APIConnectionError",
        "APITimeoutError",
        "RateLimitError",
        "ConnectError",
        "ReadTimeout",
        "RemoteProtocolError",
    }
    if name in retryable_names:
        return True
    text = str(exc).lower()
    if "connection error" in text or "rate_limit" in text or "timed out" in text:
        return True
    return False
