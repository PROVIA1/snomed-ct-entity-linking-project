"""
Agentic Reranker: LLM-based candidate reranking for SNOMED CT entity linking.

Takes top-k candidates from Stage 2 (with pre-computed enrichment data from the CSV:
FSNs, synonyms, definitions, parents, relationships) and produces a reranked ordering
using LLM reasoning informed by annotation guidelines and clinical context.

DESIGN DECISION: All candidate information is embedded directly in the prompt from
the Stage 2 enriched CSV. No external SNOMED tools are needed. The only tool is
submit_reranking. This means the agent completes in 1 turn (analyze + submit),
dramatically reducing API calls and latency.

See tdds/RERANKER_DESIGN_NOTES.md for rationale.

Reuses the LLM backend hierarchy from the verification agent.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any, Optional

import sys
from pathlib import Path

# Add parent directory to path for imports
SCRIPTS_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(SCRIPTS_DIR))

from concept_id_verification_agent.agent import (
    LLMBackend,
    AnthropicBackend,
    OllamaBackend,
    NVIDIABackend,
    OpenAIBackend,
    extract_context,
    convert_tools_to_openai_format,
    DEFAULT_MODEL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_NVIDIA_MODEL,
    DEFAULT_OPENAI_MODEL,
    MAX_TURNS,
    DEFAULT_TOPK,
)

from .config import RerankerConfig
from .tools import RERANKING_TOOL_DEFINITIONS, get_reranking_tool_handlers
from .guidelines import load_annotation_guidelines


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


def build_system_prompt(guidelines_dir: Optional[Path] = None) -> str:
    """Build the system prompt with baked-in annotation guidelines."""
    guidelines_text = load_annotation_guidelines(guidelines_dir)

    return f"""You are an expert medical coder specializing in SNOMED CT concept assignment.

Your task is to RERANK a list of candidate SNOMED concepts for a clinical text mention.
You will receive the mention text, its clinical context, and a ranked list of candidates
from an embedding-based linker WITH FULL ENRICHMENT DATA (synonyms, definitions, parent
concepts, and defining relationships). Your job is to produce a better ordering.

## CRITICAL REQUIREMENT
You MUST call `submit_reranking` with your reranked list of concept IDs. This is MANDATORY.
- DO NOT end your response with just text. You MUST call the submit_reranking tool.
- After analyzing the candidates, call `submit_reranking` with all concept IDs ordered best-to-worst.
- The task is NOT complete until you call submit_reranking.

## Annotation Guidelines

The following guidelines define how entities should be annotated and linked to SNOMED CT
concepts. Use these to inform your reranking decisions, especially entity category definitions.

{guidelines_text}

## Reranking Principles

1. **Prefer the embedding model's ranking unless you have strong evidence otherwise.**
   The embedding model is usually correct. Only reorder when you find clear reasons.

2. **Entity category match is critical.** If the mention is a clinical finding, the
   concept should have a (finding) or (disorder) semantic tag, not (procedure) or
   (body structure). Mismatched categories are the most common error.

3. **Specificity level matters.** The concept should match the specificity of the mention.
   "chest pain" should map to "Chest pain (finding)" not "Pain (finding)" (too general)
   or "Acute chest pain (finding)" (too specific unless context supports it).

4. **Clinical context determines meaning.** A generic term like "tender" in an abdominal
   exam section should map to "Abdominal tenderness" not generic "Tenderness".

5. **SNOMED hierarchy helps disambiguate.** Use the parent concepts and defining
   relationships provided for each candidate to understand how concepts relate.

6. **Synonyms reveal coverage.** Check if the mention text matches a synonym of
   any candidate - direct synonym matches are strong signals.

7. **Definitions clarify scope.** When available, definitions help distinguish
   between concepts with similar names but different meanings.

## Information Available

All information needed for reranking is provided in the candidate list:
- Fully Specified Name (FSN) with semantic tag
- Embedding similarity score (0-1)
- Synonyms (alternative terms for the concept)
- Text definition (when available in SNOMED)
- Parent concepts (is-a hierarchy)
- Defining relationships (role-value pairs like Method, Procedure site, etc.)

You have all the information you need. Analyze the candidates and call submit_reranking.
"""


# ============================================================================
# USER PROMPT
# ============================================================================

USER_PROMPT_TEMPLATE = """Please rerank the SNOMED candidate concepts for this mention:

## Mention
- **Text**: "{mention}"
- **Note ID**: {note_id}
- **Position**: characters {start}-{end}
- **Section/Entity Type**: {entity_type}

## Clinical Context
...{left_context} **[{mention}]** {right_context}...

## Candidates (from embedding-based linker, current ranking)

{candidates_text}

---

Analyze the candidates using the enrichment data provided above and determine the best ordering. Consider:
1. Does each candidate's semantic tag match the entity type?
2. Is the specificity level appropriate for the mention?
3. Does the clinical context support or contradict any candidate?
4. Do the parent concepts or defining relationships help disambiguate?
5. Does the mention text match any candidate's synonyms directly?

Call `submit_reranking` with ALL {n_candidates} concept IDs ordered from best match to worst match.
"""


# ============================================================================
# RERANKING AGENT
# ============================================================================


class RerankingAgent:
    """LLM-based agent for reranking SNOMED candidate concepts.

    Supports two backend modes:
    - API backends (anthropic, ollama, nvidia, openai): uses LLMBackend + manual agent loop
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
            else:
                raise ValueError(
                    f"Unknown backend: {backend}. "
                    "Use 'anthropic', 'ollama', 'nvidia', 'openai', or 'claude_code_sdk'"
                )

        # Build system prompt with guidelines
        self.system_prompt = build_system_prompt(self.config.guidelines_dir)

    def rerank_sync(self, input_data: RerankingInput) -> RerankingResult:
        """Synchronous reranking (for simple use cases)."""
        return asyncio.run(self.rerank(input_data))

    async def rerank(self, input_data: RerankingInput) -> RerankingResult:
        """Rerank candidates using the appropriate backend.

        Routes to SDK-based or API-based reranking depending on config.backend.
        """
        if self.use_sdk:
            return await self._rerank_with_sdk(input_data)
        return await self._rerank_with_api(input_data)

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
        left_ctx, right_ctx = extract_context(
            input_data.note_text, input_data.start, input_data.end
        )
        candidates_text = format_enriched_candidates(
            input_data.candidates, limit=input_data.top_k
        )
        user_message = USER_PROMPT_TEMPLATE.format(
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
                    "ranked_concept_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Concept IDs ordered best to worst.",
                    },
                    "confidence": {
                        "type": "string",
                        "enum": ["high", "medium", "low"],
                        "description": "Confidence in the reranked ordering.",
                    },
                    "reasoning": {
                        "type": "string",
                        "description": "Brief explanation of the ordering.",
                    },
                },
                "required": ["ranked_concept_ids", "confidence", "reasoning"],
            },
        )
        async def submit_reranking_handler(args: dict[str, Any]) -> dict[str, Any]:
            result_holder.update(args)
            return {
                "content": [{"type": "text", "text": "Reranking submitted successfully."}]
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
            ranked_ids = result_holder.get("ranked_concept_ids", [])
            ranked_ids = _validate_ranking(ranked_ids, original_ids)
            reranked_top1 = ranked_ids[0] if ranked_ids else original_top1

            return RerankingResult(
                ranked_concept_ids=ranked_ids,
                confidence=result_holder.get("confidence"),
                reasoning=result_holder.get("reasoning"),
                turns_used=turns,
                tools_called=tools_called,
                original_top1=original_top1,
                reranked_top1=reranked_top1,
                changed=reranked_top1 != original_top1,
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
        )

    async def _rerank_with_api(self, input_data: RerankingInput) -> RerankingResult:
        """Rerank using API backend (Anthropic, Ollama, NVIDIA, OpenAI).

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
        left_ctx, right_ctx = extract_context(
            input_data.note_text, input_data.start, input_data.end
        )

        candidates_text = format_enriched_candidates(
            input_data.candidates, limit=input_data.top_k
        )

        user_message = USER_PROMPT_TEMPLATE.format(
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

        # Agent loop (typically 1 turn with enriched data)
        while turns < max_turns:
            turns += 1

            stop_reason, content_blocks = await self.backend.chat(
                messages=messages,
                tools=RERANKING_TOOL_DEFINITIONS,
                system=self.system_prompt,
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
                            "Order all candidate concept IDs from best to worst match "
                            "and submit your reranking decision."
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
                    ranked_ids = result.get("ranked_concept_ids", [])
                    ranked_ids = _validate_ranking(ranked_ids, original_ids)
                    reranked_top1 = ranked_ids[0] if ranked_ids else original_top1

                    return RerankingResult(
                        ranked_concept_ids=ranked_ids,
                        confidence=result.get("confidence"),
                        reasoning=result.get("reasoning"),
                        turns_used=turns,
                        tools_called=tools_called,
                        original_top1=original_top1,
                        reranked_top1=reranked_top1,
                        changed=reranked_top1 != original_top1,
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
                result = await self.rerank(input_data)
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

    if not input_data.note_text or not input_data.note_text.strip():
        raise ValueError(
            f"RerankingInput.note_text is empty for mention '{input_data.mention}' "
            f"(note_id={input_data.note_id}). "
            "The clinical note text is required to provide context for reranking."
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
