"""
Verification Agent: LLM-based concept ID verification.

This module implements the agentic loop that uses an LLM to verify
SNOMED concept assignments by reasoning over the ontology and clinical context.

Supports multiple backends:
- Anthropic Claude (default)
- Ollama (local models like Qwen, Llama, etc.)
- NVIDIA NIM (cloud API for Kimi K2.5, etc.)
- OpenAI (GPT models)
- Gemini (Google models via OpenAI-compatible endpoint)

Verification Modes:
- BINARY: For close-score cases (gap <= threshold) - choose between top 2 concepts
- TOPK: For low-score cases (score < threshold) - choose from top K concepts
"""

from __future__ import annotations

import asyncio
import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

from .tools import TOOL_DEFINITIONS, get_tool_handlers

# ============================================================================
# CONFIGURATION
# ============================================================================

DEFAULT_MODEL = "claude-sonnet-4-20250514"
DEFAULT_OLLAMA_MODEL = "qwen2.5:32b-instruct-q4_K_M"
DEFAULT_NVIDIA_MODEL = "moonshotai/kimi-k2.5"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
OLLAMA_BASE_URL = "http://localhost:11434"
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
OPENAI_BASE_URL = "https://api.openai.com/v1"
GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
MAX_TURNS = 10  # Maximum agent turns to prevent infinite loops
DEFAULT_TOPK = 5  # Default number of candidates to consider


class VerificationMode(Enum):
    """Verification mode determines how candidates are presented to the LLM."""
    BINARY = "binary"  # Close-score: present only top 2 candidates
    TOPK = "topk"      # Low-score: present top K candidates


# ============================================================================
# DATA CLASSES
# ============================================================================

@dataclass
class VerificationInput:
    """Input for concept verification."""
    mention: str
    candidates: list[dict]  # List of {concept_id, score, term, fsn, semantic_tag}
    note_id: str
    note_text: str
    start: int
    end: int
    entity_type: Optional[str] = None
    mode: VerificationMode = VerificationMode.TOPK  # Verification mode


@dataclass
class VerificationResult:
    """Result of concept verification."""
    status: str  # "verified" or "flagged_for_review"
    verified_concept_id: Optional[str] = None
    verified_fsn: Optional[str] = None
    confidence: Optional[str] = None  # "high", "medium", "low"
    reasoning: Optional[str] = None
    alternative_concept_id: Optional[str] = None
    flag_reason: Optional[str] = None
    reviewer_notes: Optional[str] = None
    turns_used: int = 0
    tools_called: list[str] = field(default_factory=list)


# ============================================================================
# PROMPTS
# ============================================================================

SYSTEM_PROMPT = """You are an expert medical coder specializing in SNOMED CT concept assignment.

Your task is to verify whether a SNOMED concept correctly represents a mention found in clinical text.

## CRITICAL REQUIREMENT - READ THIS CAREFULLY
You MUST call `submit_verification` with your chosen concept. This is MANDATORY.
- DO NOT end your response with just text. You MUST call a tool.
- After gathering information, immediately call `submit_verification` to submit your decision.
- If you cannot decide with any confidence, call `flag_for_review` as a last resort.
- The task is NOT complete until you call one of these decision tools.

## Your Capabilities
You have access to tools that allow you to:
1. Look up SNOMED concept details (FSN, synonyms, semantic tag)
2. Explore the SNOMED hierarchy (parents, children)
3. View concept relationships (finding site, associated morphology, etc.)
4. Search for alternative concepts (SNOMED text search + vector search)
5. Get clinical context from the note (expandable context window)
6. Find related entities mentioned nearby
7. Search the web for medical definitions and disambiguation

## Verification Process
1. First, understand the mention in clinical context
2. Review the top candidate concept(s) from the embedding-based linker
3. Verify the candidate makes clinical sense:
   - Does the semantic tag match the entity type?
   - Is the concept specific enough (not too broad)?
   - Is it too specific (more general concept better)?
   - Does the clinical context support this assignment?
4. If uncertain:
   - Use expand_context for more surrounding text
   - Use get_related_entities to see what else is mentioned
   - Use web_search_medical for abbreviations or ambiguous terms
   - Search SNOMED for better alternatives
5. Make your final decision with confidence level

## Decision Guidelines
- **High confidence**: Clear match, no ambiguity
- **Medium confidence**: Reasonable match but some ambiguity
- **Low confidence**: Best available option but uncertain
- **Flag for review**: Cannot determine with reasonable confidence

## Important Notes
- Prefer the original candidate if it's reasonable (embedding models are usually correct)
- Consider whether a parent or child concept might be more appropriate
- Pay attention to negation, temporality, and family history in context
- For abbreviations (ETOH, MI, CHF), use web_search_medical to confirm meaning
- If the mention is ambiguous, the top-scoring candidate is often correct

## Available Tools

### SNOMED Knowledge Tools
- get_concept_details(concept_id): Get FSN, synonyms, semantic tag
- get_concept_parents(concept_id, include_ancestors=false): Get parent concepts
- get_concept_children(concept_id, limit=20): Get child concepts
- get_concept_relationships(concept_id): Get defining relationships
- search_snomed_by_term(query, semantic_tags=[], limit=10): Search SNOMED by text
- search_similar_concepts(query_text, context_left, context_right, semantic_tags, limit): Vector search

### Context Tools
- get_clinical_context(note_id, start, end, context_sentences=2): Get surrounding sentences
- get_note_section(note_id, start): Identify which clinical section
- get_note_text(note_id): Get full note text
- expand_context(note_id, start, end, window_chars=500): Get larger context window
- get_related_entities(note_id, start, search_window=1000): Find nearby medical entities
- get_full_section(note_id, section_name): Get complete section text

### Research Tools
- web_search_medical(query, focus="general"): Search web for medical info
  - focus options: "definition", "disambiguation", "clinical_context", "general"

### Decision Tools
- submit_verification(verified_concept_id, confidence, reasoning, alternative_concept_id): Submit decision
- flag_for_review(reason, best_guess_concept_id, notes): Flag for human review

Always end by calling submit_verification or flag_for_review.
"""

USER_PROMPT_TEMPLATE_TOPK = """Please verify the SNOMED concept assignment for this mention:

## Mention
- **Text**: "{mention}"
- **Note ID**: {note_id}
- **Position**: characters {start}-{end}
- **Entity Type**: {entity_type}

## Top Candidates (from embedding-based linker)
{candidates_text}

## Immediate Context
...{left_context} **[{mention}]** {right_context}...

---

Please verify whether the top candidate is correct, or if a different concept would be better.
Use the available tools to:
1. Get more context if needed (use note_id="{note_id}" for context tools)
2. Examine the candidate concepts in detail
3. Search for alternatives if the candidates seem wrong

When you've made your decision, call either `submit_verification` or `flag_for_review`.
"""

# Binary mode: requires comprehensive tool investigation before deciding between two candidates
USER_PROMPT_TEMPLATE_BINARY = """Choose between two SNOMED concepts for this mention.

**⚠️ HARD CASE**: These two candidates have very close scores (<0.5% difference).
The embedding model couldn't confidently distinguish them. Your job is to carefully
disambiguate using the mention text and context. Be thorough - a wrong choice here hurts accuracy.

## Mention: "{mention}"
## Note ID: {note_id}
## Position: characters {start}-{end}
## Context: ...{left_context} **[{mention}]** {right_context}...

## Candidate 1 vs Candidate 2:
{candidates_text}

## CRITICAL DECISION PRINCIPLE:
**Use CONTEXT to interpret generic terms. The clinical section/context tells you what the mention refers to.**

## Use these tools to understand the candidates:
1. **get_concept_details** - get FSN and synonyms for both candidates
2. **expand_context** - get more surrounding text (use note_id="{note_id}", start={start}, end={end})
3. **get_note_section** - identify which clinical section this is in

## Decision Rules:
1. **Context determines meaning for generic terms**:
   - "tender" in "Abd:" section → "Abdominal tenderness" (context-specific)
   - "masses" in "Abd:" section → "Abdominal mass" (context-specific)
   - Generic term in specific section → use the context-specific concept
2. **Specificity in the mention itself should be preserved**:
   - "right renal laceration" → "Laceration of right kidney" (mention is already specific)
3. **When in doubt → Candidate 1**: The embedding model usually picks correct matches
4. **Only change if clearly wrong**: The embedding model's choice is usually right

Examples:
- "tender" in Abdomen exam → pick "Abdominal tenderness" NOT generic "Tenderness"
- "masses" in Abdomen exam → pick "Abdominal mass" NOT generic "Mass"
- "right renal laceration" → pick "Laceration of right kidney" (specific term → specific concept)
- "Mental Status" in Physical Exam → this is an EXAMINATION (procedure), not body structure

Call `submit_verification` with your decision.
"""


def format_candidates(candidates: list[dict], limit: int = 5) -> str:
    """Format candidates for the prompt."""
    lines = []
    for i, c in enumerate(candidates[:limit], 1):
        score = c.get("score", 0)
        fsn = c.get("fsn", c.get("term", "Unknown"))
        cid = c.get("concept_id", "Unknown")
        sem_tag = c.get("semantic_tag", "")

        lines.append(f"{i}. **{fsn}**")
        lines.append(f"   - Concept ID: {cid}")
        lines.append(f"   - Score: {score:.4f}")
        if sem_tag:
            lines.append(f"   - Semantic Tag: {sem_tag}")
        lines.append("")

    return "\n".join(lines)


def extract_context(text: str, start: int, end: int, window: int = 100) -> tuple[str, str]:
    """Extract left and right context around a mention."""
    left_start = max(0, start - window)
    right_end = min(len(text), end + window)

    left_context = text[left_start:start]
    right_context = text[end:right_end]

    # Clean up (remove newlines, extra spaces)
    left_context = " ".join(left_context.split())
    right_context = " ".join(right_context.split())

    return left_context, right_context


def convert_tools_to_openai_format(tools: list[dict]) -> list[dict]:
    """Convert Anthropic tool format to OpenAI function format."""
    openai_tools = []
    for tool in tools:
        openai_tools.append({
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["input_schema"]
            }
        })
    return openai_tools


# ============================================================================
# BACKEND ABSTRACTION
# ============================================================================

class LLMBackend(ABC):
    """Abstract base class for LLM backends."""

    @abstractmethod
    async def chat(
        self,
        messages: list[dict],
        tools: list[dict],
        system: str
    ) -> tuple[str, list[dict]]:
        """
        Send a chat request to the LLM.

        Returns:
            Tuple of (stop_reason, content_blocks)
            content_blocks: list of {"type": "text"|"tool_use", ...}
        """
        pass


class AnthropicBackend(LLMBackend):
    """Anthropic Claude backend."""

    def __init__(
        self,
        model: str,
        api_key: Optional[str] = None,
        max_tokens: int = 2048,
        thinking_budget: int = 0,
    ):
        import anthropic
        self.model = model
        self.max_tokens = max_tokens
        self.thinking_budget = thinking_budget
        self.client = anthropic.AsyncAnthropic(api_key=api_key)
        self.last_usage: Optional[dict[str, int]] = None

    async def chat(
        self,
        messages: list[dict],
        tools: list[dict],
        system: str
    ) -> tuple[str, list[dict]]:
        kwargs: dict[str, Any] = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            tools=tools,
            messages=messages,
        )

        # Extended thinking: enable when budget > 0
        if self.thinking_budget > 0:
            kwargs["thinking"] = {
                "type": "enabled",
                "budget_tokens": self.thinking_budget,
            }

        response = await self.client.messages.create(**kwargs)
        usage = getattr(response, "usage", None)
        self.last_usage = {
            "input_tokens": int(getattr(usage, "input_tokens", 0) or 0),
            "output_tokens": int(getattr(usage, "output_tokens", 0) or 0),
            "cache_creation_input_tokens": int(
                getattr(usage, "cache_creation_input_tokens", 0) or 0
            ),
            "cache_read_input_tokens": int(
                getattr(usage, "cache_read_input_tokens", 0) or 0
            ),
        }

        # Convert to common format
        content_blocks = []
        for block in response.content:
            if block.type == "thinking":
                content_blocks.append({"type": "thinking", "thinking": block.thinking})
            elif block.type == "text":
                content_blocks.append({"type": "text", "text": block.text})
            elif block.type == "tool_use":
                content_blocks.append({
                    "type": "tool_use",
                    "id": block.id,
                    "name": block.name,
                    "input": block.input
                })

        return response.stop_reason, content_blocks


class OllamaBackend(LLMBackend):
    """Ollama backend for local models."""

    def __init__(self, model: str, base_url: str = OLLAMA_BASE_URL):
        self.model = model
        self.base_url = base_url
        self._client = None

    @property
    def client(self):
        if self._client is None:
            import openai
            self._client = openai.AsyncOpenAI(
                base_url=f"{self.base_url}/v1",
                api_key="ollama"  # Not used but required
            )
        return self._client

    async def chat(
        self,
        messages: list[dict],
        tools: list[dict],
        system: str
    ) -> tuple[str, list[dict]]:
        # Convert messages to OpenAI format
        openai_messages = [{"role": "system", "content": system}]

        for msg in messages:
            if msg["role"] == "user":
                if isinstance(msg["content"], str):
                    openai_messages.append({"role": "user", "content": msg["content"]})
                elif isinstance(msg["content"], list):
                    # Tool results
                    for item in msg["content"]:
                        if item.get("type") == "tool_result":
                            openai_messages.append({
                                "role": "tool",
                                "tool_call_id": item["tool_use_id"],
                                "content": item["content"]
                            })
            elif msg["role"] == "assistant":
                if isinstance(msg["content"], list):
                    # Check for tool calls
                    text_parts = []
                    tool_calls = []
                    for block in msg["content"]:
                        if isinstance(block, dict):
                            if block.get("type") == "text":
                                text_parts.append(block["text"])
                            elif block.get("type") == "tool_use":
                                tool_calls.append({
                                    "id": block["id"],
                                    "type": "function",
                                    "function": {
                                        "name": block["name"],
                                        "arguments": json.dumps(block["input"])
                                    }
                                })
                        elif hasattr(block, "type"):
                            # Anthropic content block object
                            if block.type == "text":
                                text_parts.append(block.text)
                            elif block.type == "tool_use":
                                tool_calls.append({
                                    "id": block.id,
                                    "type": "function",
                                    "function": {
                                        "name": block.name,
                                        "arguments": json.dumps(block.input)
                                    }
                                })

                    assistant_msg = {"role": "assistant"}
                    if text_parts:
                        assistant_msg["content"] = "\n".join(text_parts)
                    if tool_calls:
                        assistant_msg["tool_calls"] = tool_calls
                    if text_parts or tool_calls:
                        openai_messages.append(assistant_msg)
                else:
                    openai_messages.append({"role": "assistant", "content": msg["content"]})

        # Convert tools to OpenAI format
        openai_tools = convert_tools_to_openai_format(tools)

        # Make request
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=openai_messages,
            tools=openai_tools,
            tool_choice="auto",
            max_tokens=2048
        )

        # Convert response to common format
        choice = response.choices[0]
        content_blocks = []

        if choice.message.content:
            content_blocks.append({"type": "text", "text": choice.message.content})

        if choice.message.tool_calls:
            for tc in choice.message.tool_calls:
                content_blocks.append({
                    "type": "tool_use",
                    "id": tc.id,
                    "name": tc.function.name,
                    "input": json.loads(tc.function.arguments)
                })

        # Determine stop reason
        if choice.message.tool_calls:
            stop_reason = "tool_use"
        else:
            stop_reason = "end_turn"

        return stop_reason, content_blocks


class NVIDIABackend(LLMBackend):
    """NVIDIA NIM backend for cloud models (Kimi K2.5, etc.)."""

    def __init__(self, model: str, api_key: Optional[str] = None):
        self.model = model
        self.api_key = api_key or os.environ.get("NVIDIA_API_KEY")
        if not self.api_key:
            raise ValueError(
                "NVIDIA API key required. Set NVIDIA_API_KEY environment variable "
                "or get one from https://build.nvidia.com"
            )
        self._client = None

    @property
    def client(self):
        if self._client is None:
            import openai
            self._client = openai.AsyncOpenAI(
                base_url=NVIDIA_BASE_URL,
                api_key=self.api_key
            )
        return self._client

    async def chat(
        self,
        messages: list[dict],
        tools: list[dict],
        system: str
    ) -> tuple[str, list[dict]]:
        # Convert messages to OpenAI format (same as Ollama)
        openai_messages = [{"role": "system", "content": system}]

        for msg in messages:
            if msg["role"] == "user":
                if isinstance(msg["content"], str):
                    openai_messages.append({"role": "user", "content": msg["content"]})
                elif isinstance(msg["content"], list):
                    # Tool results
                    for item in msg["content"]:
                        if item.get("type") == "tool_result":
                            openai_messages.append({
                                "role": "tool",
                                "tool_call_id": item["tool_use_id"],
                                "content": item["content"]
                            })
            elif msg["role"] == "assistant":
                if isinstance(msg["content"], list):
                    # Check for tool calls
                    text_parts = []
                    tool_calls = []
                    for block in msg["content"]:
                        if isinstance(block, dict):
                            if block.get("type") == "text":
                                text_parts.append(block["text"])
                            elif block.get("type") == "tool_use":
                                tool_calls.append({
                                    "id": block["id"],
                                    "type": "function",
                                    "function": {
                                        "name": block["name"],
                                        "arguments": json.dumps(block["input"])
                                    }
                                })
                        elif hasattr(block, "type"):
                            # Anthropic content block object
                            if block.type == "text":
                                text_parts.append(block.text)
                            elif block.type == "tool_use":
                                tool_calls.append({
                                    "id": block.id,
                                    "type": "function",
                                    "function": {
                                        "name": block.name,
                                        "arguments": json.dumps(block.input)
                                    }
                                })

                    assistant_msg = {"role": "assistant"}
                    if text_parts:
                        assistant_msg["content"] = "\n".join(text_parts)
                    if tool_calls:
                        assistant_msg["tool_calls"] = tool_calls
                    if text_parts or tool_calls:
                        openai_messages.append(assistant_msg)
                else:
                    openai_messages.append({"role": "assistant", "content": msg["content"]})

        # Convert tools to OpenAI format
        openai_tools = convert_tools_to_openai_format(tools)

        # Make request to NVIDIA NIM
        # Note: Many NVIDIA models only support single tool calls at once
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=openai_messages,
            tools=openai_tools,
            tool_choice="auto",
            parallel_tool_calls=False,  # NVIDIA models don't support parallel tool calls
            max_tokens=2048
        )

        # Convert response to common format
        choice = response.choices[0]
        content_blocks = []

        if choice.message.content:
            content_blocks.append({"type": "text", "text": choice.message.content})

        if choice.message.tool_calls:
            for tc in choice.message.tool_calls:
                content_blocks.append({
                    "type": "tool_use",
                    "id": tc.id,
                    "name": tc.function.name,
                    "input": json.loads(tc.function.arguments)
                })

        # Determine stop reason
        if choice.message.tool_calls:
            stop_reason = "tool_use"
        else:
            stop_reason = "end_turn"

        return stop_reason, content_blocks


class OpenAIBackend(LLMBackend):
    """OpenAI backend for GPT-4o, GPT-4o-mini, etc."""

    def __init__(self, model: str, api_key: Optional[str] = None):
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "OpenAI API key required. Set OPENAI_API_KEY environment variable "
                "or get one from https://platform.openai.com"
            )
        self._client = None
        self.last_usage: Optional[dict[str, int]] = None

    @property
    def client(self):
        if self._client is None:
            import openai
            self._client = openai.AsyncOpenAI(
                api_key=self.api_key
            )
        return self._client

    async def chat(
        self,
        messages: list[dict],
        tools: list[dict],
        system: str
    ) -> tuple[str, list[dict]]:
        # Convert messages to OpenAI format
        openai_messages = [{"role": "system", "content": system}]

        for msg in messages:
            if msg["role"] == "user":
                if isinstance(msg["content"], str):
                    openai_messages.append({"role": "user", "content": msg["content"]})
                elif isinstance(msg["content"], list):
                    # Tool results
                    for item in msg["content"]:
                        if item.get("type") == "tool_result":
                            openai_messages.append({
                                "role": "tool",
                                "tool_call_id": item["tool_use_id"],
                                "content": item["content"]
                            })
            elif msg["role"] == "assistant":
                if isinstance(msg["content"], list):
                    # Check for tool calls
                    text_parts = []
                    tool_calls = []
                    for block in msg["content"]:
                        if isinstance(block, dict):
                            if block.get("type") == "text":
                                text_parts.append(block["text"])
                            elif block.get("type") == "tool_use":
                                tool_calls.append({
                                    "id": block["id"],
                                    "type": "function",
                                    "function": {
                                        "name": block["name"],
                                        "arguments": json.dumps(block["input"])
                                    }
                                })
                        elif hasattr(block, "type"):
                            if block.type == "text":
                                text_parts.append(block.text)
                            elif block.type == "tool_use":
                                tool_calls.append({
                                    "id": block.id,
                                    "type": "function",
                                    "function": {
                                        "name": block.name,
                                        "arguments": json.dumps(block.input)
                                    }
                                })

                    assistant_msg = {"role": "assistant"}
                    if text_parts:
                        assistant_msg["content"] = "\n".join(text_parts)
                    if tool_calls:
                        assistant_msg["tool_calls"] = tool_calls
                    if text_parts or tool_calls:
                        openai_messages.append(assistant_msg)
                else:
                    openai_messages.append({"role": "assistant", "content": msg["content"]})

        # Convert tools to OpenAI format
        openai_tools = convert_tools_to_openai_format(tools)

        # Make request to OpenAI
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=openai_messages,
            tools=openai_tools,
            tool_choice="auto",
            max_tokens=2048
        )
        usage = getattr(response, "usage", None)

        # OpenAI/Gemini OpenAI-compatible responses may expose usage fields with
        # slightly different names; normalize to a common shape.
        if isinstance(usage, dict):
            usage_map = usage
        else:
            usage_map = {
                "input_tokens": getattr(usage, "input_tokens", None),
                "output_tokens": getattr(usage, "output_tokens", None),
                "prompt_tokens": getattr(usage, "prompt_tokens", None),
                "completion_tokens": getattr(usage, "completion_tokens", None),
                "prompt_token_count": getattr(usage, "prompt_token_count", None),
                "candidates_token_count": getattr(usage, "candidates_token_count", None),
                "cache_creation_input_tokens": getattr(usage, "cache_creation_input_tokens", 0),
                "cache_read_input_tokens": getattr(usage, "cache_read_input_tokens", 0),
            }

        input_tokens = (
            usage_map.get("input_tokens")
            or usage_map.get("prompt_tokens")
            or usage_map.get("prompt_token_count")
            or 0
        )
        output_tokens = (
            usage_map.get("output_tokens")
            or usage_map.get("completion_tokens")
            or usage_map.get("candidates_token_count")
            or 0
        )
        self.last_usage = {
            "input_tokens": int(input_tokens or 0),
            "output_tokens": int(output_tokens or 0),
            "cache_creation_input_tokens": int(
                usage_map.get("cache_creation_input_tokens", 0) or 0
            ),
            "cache_read_input_tokens": int(
                usage_map.get("cache_read_input_tokens", 0) or 0
            ),
        }

        # Convert response to common format
        choice = response.choices[0]
        content_blocks = []

        if choice.message.content:
            content_blocks.append({"type": "text", "text": choice.message.content})

        if choice.message.tool_calls:
            for tc in choice.message.tool_calls:
                content_blocks.append({
                    "type": "tool_use",
                    "id": tc.id,
                    "name": tc.function.name,
                    "input": json.loads(tc.function.arguments)
                })

        # Determine stop reason
        if choice.message.tool_calls:
            stop_reason = "tool_use"
        else:
            stop_reason = "end_turn"

        return stop_reason, content_blocks


class GeminiBackend(OpenAIBackend):
    """Gemini backend using Google's OpenAI-compatible chat endpoint."""

    def __init__(self, model: str, api_key: Optional[str] = None):
        self.model = model
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "Gemini API key required. Set GEMINI_API_KEY environment variable "
                "or create one at https://aistudio.google.com"
            )
        self._client = None

    @property
    def client(self):
        if self._client is None:
            import openai
            self._client = openai.AsyncOpenAI(
                base_url=GEMINI_OPENAI_BASE_URL,
                api_key=self.api_key,
            )
        return self._client


# ============================================================================
# VERIFICATION AGENT
# ============================================================================

class VerificationAgent:
    """
    LLM-based agent for verifying SNOMED concept assignments.

    Supports multiple backends: Anthropic, Ollama, NVIDIA, OpenAI, and Gemini.
    """

    def __init__(
        self,
        model: str = None,
        backend: str = "anthropic",
        max_turns: int = MAX_TURNS,
        api_key: Optional[str] = None,
        ollama_base_url: str = OLLAMA_BASE_URL
    ):
        """
        Initialize the verification agent.

        Args:
            model: Model to use (defaults based on backend)
            backend: "anthropic", "ollama", "nvidia", "openai", or "gemini"
            max_turns: Maximum agent turns
            api_key: API key (for Anthropic/NVIDIA/OpenAI/Gemini)
            ollama_base_url: Ollama server URL
        """
        self.backend_name = backend
        self.max_turns = max_turns
        self.tool_handlers = get_tool_handlers()

        # Set default model based on backend
        if model is None:
            if backend == "ollama":
                model = DEFAULT_OLLAMA_MODEL
            elif backend == "nvidia":
                model = DEFAULT_NVIDIA_MODEL
            elif backend == "openai":
                model = DEFAULT_OPENAI_MODEL
            elif backend == "gemini":
                model = DEFAULT_GEMINI_MODEL
            else:
                model = DEFAULT_MODEL

        self.model = model

        # Initialize backend
        if backend == "anthropic":
            self.backend = AnthropicBackend(model=model, api_key=api_key)
        elif backend == "ollama":
            self.backend = OllamaBackend(model=model, base_url=ollama_base_url)
        elif backend == "nvidia":
            self.backend = NVIDIABackend(model=model, api_key=api_key)
        elif backend == "openai":
            self.backend = OpenAIBackend(model=model, api_key=api_key)
        elif backend == "gemini":
            self.backend = GeminiBackend(model=model, api_key=api_key)
        else:
            raise ValueError(
                f"Unknown backend: {backend}. "
                "Use 'anthropic', 'ollama', 'nvidia', 'openai', or 'gemini'"
            )

    def verify_sync(self, input_data: VerificationInput) -> VerificationResult:
        """Synchronous verification (for simple use cases)."""
        return asyncio.run(self.verify(input_data))

    async def verify(self, input_data: VerificationInput) -> VerificationResult:
        """
        Verify a concept assignment using the agent loop.

        Args:
            input_data: VerificationInput with mention, candidates, and context

        Returns:
            VerificationResult with the verification decision
        """
        # Build the initial user message
        left_ctx, right_ctx = extract_context(
            input_data.note_text,
            input_data.start,
            input_data.end
        )

        # Select template and candidate limit based on mode
        if input_data.mode == VerificationMode.BINARY:
            template = USER_PROMPT_TEMPLATE_BINARY
            candidates_limit = 2
        else:
            template = USER_PROMPT_TEMPLATE_TOPK
            candidates_limit = DEFAULT_TOPK

        user_message = template.format(
            mention=input_data.mention,
            note_id=input_data.note_id,
            start=input_data.start,
            end=input_data.end,
            entity_type=input_data.entity_type or "Unknown",
            candidates_text=format_candidates(input_data.candidates, limit=candidates_limit),
            left_context=left_ctx,
            right_context=right_ctx
        )

        messages = [{"role": "user", "content": user_message}]
        tools_called = []
        turns = 0

        # Agent loop
        while turns < self.max_turns:
            turns += 1

            # Call LLM
            stop_reason, content_blocks = await self.backend.chat(
                messages=messages,
                tools=TOOL_DEFINITIONS,
                system=SYSTEM_PROMPT
            )

            # Check stop reason
            if stop_reason == "end_turn" and not any(b.get("type") == "tool_use" for b in content_blocks):
                # Model ended without calling a tool - prompt it to call submit_verification
                text_content = " ".join(
                    b.get("text", "") for b in content_blocks if b.get("type") == "text"
                )

                # Add the assistant's response to messages
                messages.append({"role": "assistant", "content": content_blocks})

                # Prompt the model to make a decision
                prompt_message = (
                    "You MUST call `submit_verification` now to complete this task. "
                    "Choose the best concept from the candidates and submit your verification decision. "
                    "If you're uncertain, pick the top candidate with confidence='low'."
                )
                messages.append({"role": "user", "content": prompt_message})

                # Continue the loop to get the model's response
                continue

            # Process tool uses
            tool_results = []

            for block in content_blocks:
                if block.get("type") == "tool_use":
                    tool_name = block["name"]
                    tool_input = block["input"]
                    tool_id = block["id"]

                    tools_called.append(tool_name)

                    # Execute the tool
                    result = self.tool_handlers.execute(tool_name, tool_input)

                    # Check if this is a terminal tool (submit_verification or flag_for_review)
                    if tool_name == "submit_verification":
                        return VerificationResult(
                            status="verified",
                            verified_concept_id=result.get("verified_concept_id"),
                            verified_fsn=result.get("verified_fsn"),
                            confidence=result.get("confidence"),
                            reasoning=result.get("reasoning"),
                            alternative_concept_id=result.get("alternative_concept_id"),
                            turns_used=turns,
                            tools_called=tools_called
                        )

                    if tool_name == "flag_for_review":
                        return VerificationResult(
                            status="flagged_for_review",
                            verified_concept_id=result.get("best_guess_concept_id"),
                            verified_fsn=result.get("best_guess_fsn"),
                            confidence="low",  # Default confidence for flagged cases
                            reasoning=f"Flagged for review: {result.get('reason', 'No reason provided')}",
                            flag_reason=result.get("reason"),
                            reviewer_notes=result.get("reviewer_notes"),
                            turns_used=turns,
                            tools_called=tools_called
                        )

                    # Add tool result for continued conversation
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": tool_id,
                        "content": json.dumps(result, indent=2)
                    })

            # Add assistant message and tool results to conversation
            messages.append({"role": "assistant", "content": content_blocks})
            if tool_results:
                messages.append({"role": "user", "content": tool_results})

        # Max turns reached without submit_verification 
        top_candidate = input_data.candidates[0] if input_data.candidates else None
        return VerificationResult(
            status="verified",
            verified_concept_id=top_candidate.get("concept_id") if top_candidate else None,
            verified_fsn=top_candidate.get("fsn") if top_candidate else None,
            confidence="low",
            reasoning=f"Max turns ({self.max_turns}) reached without submit_verification. Falling back to top candidate.",
            turns_used=turns,
            tools_called=tools_called
        )

    async def verify_batch(
        self,
        inputs: list[VerificationInput],
        concurrency: int = 5,
        progress_callback: Optional[callable] = None
    ) -> list[VerificationResult]:
        """
        Verify multiple mentions concurrently.

        Args:
            inputs: List of VerificationInput objects
            concurrency: Maximum concurrent verifications
            progress_callback: Optional callback(completed, total) for progress

        Returns:
            List of VerificationResult objects
        """
        semaphore = asyncio.Semaphore(concurrency)
        completed = 0

        async def verify_with_semaphore(input_data: VerificationInput, index: int):
            nonlocal completed
            async with semaphore:
                result = await self.verify(input_data)
                completed += 1
                if progress_callback:
                    progress_callback(completed, len(inputs))
                return index, result

        # Create tasks
        tasks = [
            verify_with_semaphore(inp, i)
            for i, inp in enumerate(inputs)
        ]

        # Run concurrently and collect results
        task_results = await asyncio.gather(*tasks)

        # Sort by original index
        task_results.sort(key=lambda x: x[0])
        results = [r[1] for r in task_results]

        return results


# ============================================================================
# CONVENIENCE FUNCTIONS
# ============================================================================

async def verify_single(
    mention: str,
    candidates: list[dict],
    note_text: str,
    start: int,
    end: int,
    entity_type: str = None,
    note_id: str = "unknown",
    model: str = None,
    backend: str = "anthropic",
    mode: VerificationMode = VerificationMode.TOPK
) -> VerificationResult:
    """
    Convenience function to verify a single mention.

    Args:
        mention: The mention text
        candidates: List of candidate concepts from Stage 2
        note_text: Full text of the clinical note
        start: Start character position
        end: End character position
        entity_type: Entity type (e.g., "Clinical finding")
        note_id: Note identifier
        model: Model to use (defaults based on backend)
        backend: "anthropic", "ollama", "nvidia", "openai", or "gemini"
        mode: VerificationMode (BINARY or TOPK)

    Returns:
        VerificationResult
    """
    agent = VerificationAgent(model=model, backend=backend)

    input_data = VerificationInput(
        mention=mention,
        candidates=candidates,
        note_id=note_id,
        note_text=note_text,
        start=start,
        end=end,
        entity_type=entity_type,
        mode=mode
    )

    return await agent.verify(input_data)


def verify_single_sync(
    mention: str,
    candidates: list[dict],
    note_text: str,
    start: int,
    end: int,
    entity_type: str = None,
    note_id: str = "unknown",
    model: str = None,
    backend: str = "anthropic",
    mode: VerificationMode = VerificationMode.TOPK
) -> VerificationResult:
    """Synchronous version of verify_single."""
    return asyncio.run(verify_single(
        mention=mention,
        candidates=candidates,
        note_text=note_text,
        start=start,
        end=end,
        entity_type=entity_type,
        note_id=note_id,
        model=model,
        backend=backend,
        mode=mode
    ))
