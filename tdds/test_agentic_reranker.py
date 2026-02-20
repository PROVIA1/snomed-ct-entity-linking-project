"""
Unit tests for the Agentic Reranker.

All tests use mocked LLM backends - no API calls are made.

Design: The reranker embeds all candidate enrichment data (FSNs, synonyms,
definitions, parents, relationships) from the Stage 2 enriched CSV directly
in the prompt. The only tool is submit_reranking. No external SNOMED tools.

See tdds/RERANKER_DESIGN_NOTES.md for rationale.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pandas as pd
import pytest

# Add scripts directory to path
SCRIPTS_DIR = Path(__file__).parent.parent / "research" / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))


# ============================================================================
# 1. CONFIG TESTS
# ============================================================================


class TestRerankerConfig:
    def test_defaults(self):
        from agentic_reranker.config import RerankerConfig

        config = RerankerConfig()
        assert config.model is None
        assert config.backend == "anthropic"
        assert config.max_turns == 10
        assert config.top_k == 5
        assert config.context_window_chars == 120
        assert config.system_prompt_max_chars == 20000
        assert config.concurrency == 5
        assert config.guidelines_dir is None
        assert config.output_dir is None
        assert config.autosave_interval == 100

    def test_override(self):
        from agentic_reranker.config import RerankerConfig

        config = RerankerConfig(
            model="gpt-4o",
            backend="openai",
            max_turns=20,
            top_k=10,
            context_window_chars=24,
            system_prompt_max_chars=15000,
            concurrency=3,
            autosave_interval=50,
        )
        assert config.model == "gpt-4o"
        assert config.backend == "openai"
        assert config.max_turns == 20
        assert config.top_k == 10
        assert config.context_window_chars == 24
        assert config.system_prompt_max_chars == 15000
        assert config.concurrency == 3
        assert config.autosave_interval == 50

    def test_guidelines_dir_path(self, tmp_path):
        from agentic_reranker.config import RerankerConfig

        config = RerankerConfig(guidelines_dir=tmp_path)
        assert config.guidelines_dir == tmp_path

    def test_resolve_model_uses_gemini_env_var(self, monkeypatch):
        from agentic_reranker.config import RerankerConfig

        monkeypatch.setenv("GEMINI_MODEL", "gemini-test-model")
        config = RerankerConfig(backend="gemini")
        assert config.resolve_model("gemini-default") == "gemini-test-model"


# ============================================================================
# 2. GUIDELINES LOADING TESTS
# ============================================================================


class TestGuidelinesLoading:
    def test_load_returns_nonempty(self):
        from agentic_reranker.guidelines import load_annotation_guidelines

        result = load_annotation_guidelines()
        assert isinstance(result, str)
        assert len(result) > 0

    def test_contains_entity_categories(self):
        from agentic_reranker.guidelines import load_annotation_guidelines

        result = load_annotation_guidelines()
        # The entity categories file defines key entity types
        assert "finding" in result.lower() or "disorder" in result.lower()

    def test_empty_dir_returns_fallback(self, tmp_path):
        from agentic_reranker.guidelines import load_annotation_guidelines

        result = load_annotation_guidelines(guidelines_dir=tmp_path)
        assert result == "(No annotation guidelines found)"

    def test_loads_specific_files(self, tmp_path):
        from agentic_reranker.guidelines import load_annotation_guidelines, GUIDELINE_FILES

        # Create a test guideline file
        (tmp_path / GUIDELINE_FILES[0]).write_text("# Test Entity Categories\nFinding, Procedure")
        result = load_annotation_guidelines(guidelines_dir=tmp_path)
        assert "Test Entity Categories" in result
        assert "Finding, Procedure" in result


# ============================================================================
# 3. TOOL HANDLER TESTS
# ============================================================================


class TestRerankingToolHandlers:
    def test_submit_reranking_returns_structure(self):
        from agentic_reranker.tools import RerankingToolHandlers

        handlers = RerankingToolHandlers()
        result = handlers.submit_reranking(
            action="rerank",
            ranked_concept_ids=["123", "456", "789"],
            confidence="high",
            reasoning="Clear match",
        )
        assert result["status"] == "reranked"
        assert result["action"] == "rerank"
        assert result["ranked_concept_ids"] == ["123", "456", "789"]
        assert result["confidence"] == "high"
        assert result["reasoning"] == "Clear match"

    def test_execute_dispatches_submit_reranking(self):
        from agentic_reranker.tools import RerankingToolHandlers

        handlers = RerankingToolHandlers()
        result = handlers.execute(
            "submit_reranking",
            {
                "action": "rerank",
                "ranked_concept_ids": ["111", "222"],
                "confidence": "medium",
                "reasoning": "test",
            },
        )
        assert result["status"] == "reranked"
        assert result["ranked_concept_ids"] == ["111", "222"]

    def test_execute_returns_error_for_unknown_tool(self):
        from agentic_reranker.tools import RerankingToolHandlers

        handlers = RerankingToolHandlers()
        result = handlers.execute("get_concept_details", {"concept_id": "123"})
        assert "error" in result
        assert "submit_reranking" in result["error"]

    def test_only_submit_reranking_in_tool_definitions(self):
        from agentic_reranker.tools import RERANKING_TOOL_DEFINITIONS

        assert len(RERANKING_TOOL_DEFINITIONS) == 1
        assert RERANKING_TOOL_DEFINITIONS[0]["name"] == "submit_reranking"

    def test_submit_reranking_schema_has_required_fields(self):
        from agentic_reranker.tools import SUBMIT_RERANKING_TOOL

        schema = SUBMIT_RERANKING_TOOL["input_schema"]
        assert "action" in schema["properties"]
        assert "ranked_concept_ids" in schema["properties"]
        assert "confidence" in schema["properties"]
        assert "reasoning" in schema["properties"]
        assert set(schema["required"]) == {"action", "confidence", "reasoning"}


# ============================================================================
# 4. ENRICHED CANDIDATE FORMATTING TESTS
# ============================================================================


class TestFormatEnrichedCandidates:
    def test_formats_basic_candidate(self):
        from agentic_reranker.agent import format_enriched_candidates

        candidates = [
            {
                "concept_id": "12345",
                "fsn": "Chest pain (finding)",
                "score": 0.95,
                "semantic_tag": "finding",
                "synonyms": ["Chest pain", "Thoracic pain"],
                "definition": "Pain in the chest region.",
                "parents": [{"concept_id": "22253000", "term": "Pain"}],
                "relationships": ["Finding site:Thorax"],
            }
        ]
        result = format_enriched_candidates(candidates, limit=5)

        assert "12345" in result
        assert "Chest pain (finding)" in result
        assert "0.9500" in result
        assert "(finding)" in result
        assert "Thoracic pain" in result
        assert "Pain in the chest region" in result
        assert "Pain" in result
        assert "Finding site:Thorax" in result

    def test_raises_on_missing_concept_id(self):
        from agentic_reranker.agent import format_enriched_candidates

        candidates = [{"fsn": "Test (finding)", "score": 0.9}]
        with pytest.raises(ValueError, match="missing 'concept_id'"):
            format_enriched_candidates(candidates)

    def test_raises_on_missing_fsn(self):
        from agentic_reranker.agent import format_enriched_candidates

        candidates = [{"concept_id": "123", "score": 0.9}]
        with pytest.raises(ValueError, match="missing 'fsn'"):
            format_enriched_candidates(candidates)

    def test_handles_nan_fsn(self):
        from agentic_reranker.agent import format_enriched_candidates

        candidates = [{"concept_id": "123", "score": 0.9, "fsn": "nan"}]
        with pytest.raises(ValueError, match="missing 'fsn'"):
            format_enriched_candidates(candidates)

    def test_truncates_long_definition(self):
        from agentic_reranker.agent import format_enriched_candidates

        long_def = "x" * 500
        candidates = [
            {
                "concept_id": "123",
                "fsn": "Test (finding)",
                "score": 0.9,
                "definition": long_def,
            }
        ]
        result = format_enriched_candidates(candidates)
        assert "..." in result
        assert len(result) < len(long_def) + 200  # truncated

    def test_works_with_minimal_data(self):
        """Agent should work with just concept_id, fsn, and score."""
        from agentic_reranker.agent import format_enriched_candidates

        candidates = [
            {"concept_id": "123", "fsn": "Test (finding)", "score": 0.9},
            {"concept_id": "456", "fsn": "Other (procedure)", "score": 0.8},
        ]
        result = format_enriched_candidates(candidates)
        assert "123" in result
        assert "456" in result

    def test_respects_limit(self):
        from agentic_reranker.agent import format_enriched_candidates

        candidates = [
            {"concept_id": str(i), "fsn": f"Concept {i} (finding)", "score": 0.9 - i * 0.1}
            for i in range(10)
        ]
        result = format_enriched_candidates(candidates, limit=3)
        assert "Concept 0" in result
        assert "Concept 2" in result
        assert "Concept 3" not in result


# ============================================================================
# 5. INPUT VALIDATION TESTS
# ============================================================================


class TestInputValidation:
    def test_empty_mention_raises(self):
        from agentic_reranker.agent import _validate_input, RerankingInput

        inp = RerankingInput(
            mention="", candidates=[{"concept_id": "1", "fsn": "A"}],
            note_id="n1", note_text="text", start=0, end=0,
        )
        with pytest.raises(ValueError, match="mention is empty"):
            _validate_input(inp)

    def test_no_candidates_raises(self):
        from agentic_reranker.agent import _validate_input, RerankingInput

        inp = RerankingInput(
            mention="test", candidates=[],
            note_id="n1", note_text="text", start=0, end=4,
        )
        with pytest.raises(ValueError, match="candidates is empty"):
            _validate_input(inp)

    def test_no_note_text_raises(self):
        from agentic_reranker.agent import _validate_input, RerankingInput

        inp = RerankingInput(
            mention="test", candidates=[{"concept_id": "1", "fsn": "A"}],
            note_id="n1", note_text="", start=0, end=4,
        )
        with pytest.raises(ValueError, match="note_text is empty"):
            _validate_input(inp)

    def test_candidate_missing_concept_id_raises(self):
        from agentic_reranker.agent import _validate_input, RerankingInput

        inp = RerankingInput(
            mention="test", candidates=[{"fsn": "A (finding)"}],
            note_id="n1", note_text="text with test", start=10, end=14,
        )
        with pytest.raises(ValueError, match="missing 'concept_id'"):
            _validate_input(inp)

    def test_candidate_missing_fsn_raises(self):
        from agentic_reranker.agent import _validate_input, RerankingInput

        inp = RerankingInput(
            mention="test", candidates=[{"concept_id": "123"}],
            note_id="n1", note_text="text with test", start=10, end=14,
        )
        with pytest.raises(ValueError, match="missing 'fsn'"):
            _validate_input(inp)

    def test_valid_input_passes(self):
        from agentic_reranker.agent import _validate_input, RerankingInput

        inp = RerankingInput(
            mention="test",
            candidates=[{"concept_id": "123", "fsn": "Test (finding)", "score": 0.9}],
            note_id="n1", note_text="text with test in it", start=10, end=14,
        )
        _validate_input(inp)  # Should not raise

    def test_context_only_input_passes(self):
        from agentic_reranker.agent import _validate_input, RerankingInput

        inp = RerankingInput(
            mention="test",
            candidates=[{"concept_id": "123", "fsn": "Test (finding)", "score": 0.9}],
            note_id="n1",
            note_text="",
            start=10,
            end=14,
            left_context="text with",
            right_context="in it",
        )
        _validate_input(inp)  # Should not raise when explicit context is provided


# ============================================================================
# 6. ENRICHMENT PARSING TESTS
# ============================================================================


class TestEnrichmentParsing:
    def test_parse_synonyms(self):
        from agentic_reranker.run_reranking import _parse_synonyms

        result = _parse_synonyms("Surgical procedure;;Operation;;Surgery")
        assert result == ["Surgical procedure", "Operation", "Surgery"]

    def test_parse_synonyms_empty(self):
        from agentic_reranker.run_reranking import _parse_synonyms

        assert _parse_synonyms("") == []
        assert _parse_synonyms("nan") == []
        assert _parse_synonyms(None) == []

    def test_parse_parents(self):
        from agentic_reranker.run_reranking import _parse_parents

        result = _parse_parents("71388002:Procedure;;87150006:Enterostomy")
        assert len(result) == 2
        assert result[0] == {"concept_id": "71388002", "term": "Procedure"}
        assert result[1] == {"concept_id": "87150006", "term": "Enterostomy"}

    def test_parse_parents_empty(self):
        from agentic_reranker.run_reranking import _parse_parents

        assert _parse_parents("") == []
        assert _parse_parents("nan") == []

    def test_parse_relationships(self):
        from agentic_reranker.run_reranking import _parse_relationships

        result = _parse_relationships("Method:Excision - action;;Procedure site - Direct:Intestinal tract")
        assert len(result) == 2
        assert "Excision" in result[0]
        assert "Intestinal tract" in result[1]

    def test_parse_relationships_empty(self):
        from agentic_reranker.run_reranking import _parse_relationships

        assert _parse_relationships("") == []
        assert _parse_relationships("nan") == []


# ============================================================================
# 7. AGENT LOOP TESTS (MOCKED BACKEND)
# ============================================================================


def _make_mock_backend(responses: list[tuple[str, list[dict]]]):
    """Create a mock LLM backend that returns predetermined responses."""
    mock = AsyncMock()
    mock.chat = AsyncMock(side_effect=responses)
    return mock


def _make_reranking_input(
    candidates: list[dict] | None = None,
) -> "RerankingInput":
    from agentic_reranker.agent import RerankingInput

    if candidates is None:
        candidates = [
            {
                "concept_id": "100", "score": 0.95,
                "term": "Concept A", "fsn": "Concept A (finding)",
                "semantic_tag": "finding",
                "synonyms": ["Concept A alt"], "parents": [{"concept_id": "999", "term": "Parent A"}],
            },
            {
                "concept_id": "200", "score": 0.90,
                "term": "Concept B", "fsn": "Concept B (disorder)",
                "semantic_tag": "disorder",
                "synonyms": ["Concept B alt"], "parents": [{"concept_id": "998", "term": "Parent B"}],
            },
            {
                "concept_id": "300", "score": 0.85,
                "term": "Concept C", "fsn": "Concept C (finding)",
                "semantic_tag": "finding",
                "synonyms": [], "parents": [],
            },
        ]

    return RerankingInput(
        mention="chest pain",
        candidates=candidates,
        note_id="note_001",
        note_text="Patient presents with chest pain and shortness of breath.",
        start=25,
        end=35,
        entity_type="Clinical finding",
        top_k=5,
    )


class TestRerankingAgentLoop:
    @pytest.mark.asyncio
    async def test_returns_result_on_first_turn(self):
        """Agent calls submit_reranking on first turn -> immediate result."""
        from agentic_reranker.agent import RerankingAgent, RerankingResult
        from agentic_reranker.config import RerankerConfig

        config = RerankerConfig(backend="anthropic")
        agent = RerankingAgent(config=config)

        # Mock backend: returns submit_reranking tool call immediately
        agent.backend = _make_mock_backend([
            (
                "tool_use",
                [
                    {"type": "text", "text": "I'll rerank these candidates."},
                    {
                        "type": "tool_use",
                        "id": "call_1",
                        "name": "submit_reranking",
                        "input": {
                            "action": "rerank",
                            "ranked_concept_ids": ["200", "100", "300"],
                            "confidence": "high",
                            "reasoning": "200 is a better match",
                        },
                    },
                ],
            )
        ])

        input_data = _make_reranking_input()
        result = await agent.rerank(input_data)

        assert isinstance(result, RerankingResult)
        assert result.ranked_concept_ids == ["200", "100", "300"]
        assert result.confidence == "high"
        assert result.turns_used == 1
        assert result.original_top1 == "100"
        assert result.reranked_top1 == "200"
        assert result.changed is True

    @pytest.mark.asyncio
    async def test_max_turns_fallback(self):
        """Max turns reached -> returns original ordering."""
        from agentic_reranker.agent import RerankingAgent
        from agentic_reranker.config import RerankerConfig

        config = RerankerConfig(backend="anthropic", max_turns=2)
        agent = RerankingAgent(config=config)

        # Mock backend: always returns text-only, gets prompted, then text-only again
        agent.backend = _make_mock_backend([
            ("end_turn", [{"type": "text", "text": "Let me think..."}]),
            ("end_turn", [{"type": "text", "text": "Still thinking..."}]),
        ])

        input_data = _make_reranking_input()
        result = await agent.rerank(input_data)

        assert result.ranked_concept_ids == ["100", "200", "300"]
        assert result.confidence == "low"
        assert result.changed is False
        assert result.turns_used == 2

    @pytest.mark.asyncio
    async def test_prompted_to_call_terminal_tool(self):
        """Agent ends without tool call -> gets prompted -> calls submit_reranking."""
        from agentic_reranker.agent import RerankingAgent
        from agentic_reranker.config import RerankerConfig

        config = RerankerConfig(backend="anthropic", max_turns=5)
        agent = RerankingAgent(config=config)

        # Turn 1: text-only response (no tool call)
        # Turn 2: prompted, calls submit_reranking
        agent.backend = _make_mock_backend([
            (
                "end_turn",
                [{"type": "text", "text": "I think 100 is best."}],
            ),
            (
                "tool_use",
                [
                    {
                        "type": "tool_use",
                        "id": "call_1",
                        "name": "submit_reranking",
                        "input": {
                            "action": "rerank",
                            "ranked_concept_ids": ["100", "200", "300"],
                            "confidence": "medium",
                            "reasoning": "100 is the best match",
                        },
                    },
                ],
            ),
        ])

        input_data = _make_reranking_input()
        result = await agent.rerank(input_data)

        assert result.ranked_concept_ids == ["100", "200", "300"]
        assert result.turns_used == 2

    @pytest.mark.asyncio
    async def test_missing_candidate_ids_appended(self):
        """Agent omits some candidates -> they get appended at end."""
        from agentic_reranker.agent import RerankingAgent
        from agentic_reranker.config import RerankerConfig

        config = RerankerConfig(backend="anthropic")
        agent = RerankingAgent(config=config)

        # Agent only returns 2 of 3 candidates
        agent.backend = _make_mock_backend([
            (
                "tool_use",
                [
                    {
                        "type": "tool_use",
                        "id": "call_1",
                        "name": "submit_reranking",
                        "input": {
                            "action": "rerank",
                            "ranked_concept_ids": ["200", "100"],  # Missing 300
                            "confidence": "medium",
                            "reasoning": "test",
                        },
                    },
                ],
            ),
        ])

        input_data = _make_reranking_input()
        result = await agent.rerank(input_data)

        assert result.ranked_concept_ids == ["200", "100", "300"]  # 300 appended

    @pytest.mark.asyncio
    async def test_new_concept_prepended(self):
        """Agent introduces new concept -> it's kept in the ranking."""
        from agentic_reranker.agent import RerankingAgent
        from agentic_reranker.config import RerankerConfig

        config = RerankerConfig(backend="anthropic")
        agent = RerankingAgent(config=config)

        # Agent adds a new concept "999" not in original candidates
        agent.backend = _make_mock_backend([
            (
                "tool_use",
                [
                    {
                        "type": "tool_use",
                        "id": "call_1",
                        "name": "submit_reranking",
                        "input": {
                            "action": "rerank",
                            "ranked_concept_ids": ["999", "100", "200", "300"],
                            "confidence": "high",
                            "reasoning": "Found better concept",
                        },
                    },
                ],
            ),
        ])

        input_data = _make_reranking_input()
        result = await agent.rerank(input_data)

        assert result.ranked_concept_ids == ["999", "100", "200", "300"]
        assert result.reranked_top1 == "999"
        assert result.changed is True


# ============================================================================
# 8. OUTPUT FORMAT TESTS
# ============================================================================


class TestOutputFormat:
    def test_mentions_to_reranked_dataframe_columns(self):
        from agentic_reranker.run_reranking import mentions_to_reranked_dataframe

        mentions = [
            {
                "note_id": "note_001",
                "start": 10,
                "end": 20,
                "mention": "chest pain",
                "top_score": 0.95,
                "candidates": [
                    {"concept_id": "100", "score": 0.95},
                    {"concept_id": "200", "score": 0.90},
                ],
                "reranking": {
                    "ranked_concept_ids": ["200", "100"],
                    "confidence": "high",
                    "reasoning": "Better match",
                    "turns_used": 1,
                    "tools_called": ["submit_reranking"],
                    "original_top1": "100",
                    "reranked_top1": "200",
                    "changed": True,
                },
            }
        ]

        df = mentions_to_reranked_dataframe(mentions)

        # eval_topk-compatible columns
        assert "note_id" in df.columns
        assert "start" in df.columns
        assert "end" in df.columns
        assert "mention" in df.columns
        assert "concept_id" in df.columns
        assert "concept_candidates" in df.columns
        assert "score" in df.columns

        # Diagnostic columns
        assert "original_concept_id" in df.columns
        assert "original_concept_candidates" in df.columns
        assert "was_reranked" in df.columns
        assert "rerank_changed_top1" in df.columns
        assert "rerank_changed_any" in df.columns
        assert "rerank_confidence" in df.columns
        assert "rerank_reasoning" in df.columns
        assert "rerank_turns_used" in df.columns
        assert "rerank_tools_called" in df.columns
        assert "original_top1_score" in df.columns
        assert "original_top2_score" in df.columns
        assert "original_top1_gap" in df.columns

    def test_reranked_top1_is_concept_id(self):
        from agentic_reranker.run_reranking import mentions_to_reranked_dataframe

        mentions = [
            {
                "note_id": "n1",
                "start": 0,
                "end": 5,
                "mention": "test",
                "top_score": 0.9,
                "candidates": [
                    {"concept_id": "AAA"},
                    {"concept_id": "BBB"},
                ],
                "reranking": {
                    "ranked_concept_ids": ["BBB", "AAA"],
                    "confidence": "high",
                    "reasoning": "test",
                    "turns_used": 1,
                    "tools_called": [],
                    "original_top1": "AAA",
                    "reranked_top1": "BBB",
                    "changed": True,
                },
            }
        ]

        df = mentions_to_reranked_dataframe(mentions)
        assert df.iloc[0]["concept_id"] == "BBB"
        assert df.iloc[0]["concept_candidates"] == "BBB|AAA"

    def test_unreranked_mention_keeps_original(self):
        from agentic_reranker.run_reranking import mentions_to_reranked_dataframe

        mentions = [
            {
                "note_id": "n1",
                "start": 0,
                "end": 5,
                "mention": "test",
                "top_score": 0.99,
                "candidates": [
                    {"concept_id": "AAA"},
                    {"concept_id": "BBB"},
                ],
                # No "reranking" key -> not reranked
            }
        ]

        df = mentions_to_reranked_dataframe(mentions)
        assert df.iloc[0]["concept_id"] == "AAA"
        assert df.iloc[0]["was_reranked"] == False

    def test_parse_candidates_compatibility(self):
        """Verify that eval_topk's parse_candidates works on reranked output."""
        from agentic_reranker.run_reranking import mentions_to_reranked_dataframe
        from eval_topk import parse_candidates

        mentions = [
            {
                "note_id": "n1",
                "start": 0,
                "end": 5,
                "mention": "test",
                "top_score": 0.9,
                "candidates": [
                    {"concept_id": "111"},
                    {"concept_id": "222"},
                    {"concept_id": "333"},
                ],
                "reranking": {
                    "ranked_concept_ids": ["222", "111", "333"],
                    "confidence": "high",
                    "reasoning": "test",
                    "turns_used": 1,
                    "tools_called": [],
                    "original_top1": "111",
                    "reranked_top1": "222",
                    "changed": True,
                },
            }
        ]

        df = mentions_to_reranked_dataframe(mentions)
        row = df.iloc[0].to_dict()
        cands = parse_candidates(row)

        assert cands == ["222", "111", "333"]

    def test_gap_guardrail_blocks_top1_change(self):
        from agentic_reranker.run_reranking import mentions_to_reranked_dataframe

        mentions = [
            {
                "note_id": "n1",
                "start": 0,
                "end": 4,
                "mention": "test",
                "top_score": 0.99,
                "candidates": [
                    {"concept_id": "A", "score": 0.99},
                    {"concept_id": "B", "score": 0.90},
                ],
                "reranking": {
                    "action": "rerank",
                    "ranked_concept_ids": ["B", "A"],
                    "changed": True,
                    "confidence": "high",
                    "reasoning": "test",
                },
            }
        ]

        df = mentions_to_reranked_dataframe(
            mentions,
            max_top1_gap_for_change=0.05,
        )
        assert df.iloc[0]["concept_id"] == "A"
        assert df.iloc[0]["rerank_changed_top1"] == False
        assert str(df.iloc[0]["guardrail_reason"]).startswith("gap_gate:")

    def test_modify_span_same_top1_tracks_any_change_not_top1_change(self):
        from agentic_reranker.run_reranking import mentions_to_reranked_dataframe

        mentions = [
            {
                "note_id": "n1",
                "start": 10,
                "end": 14,
                "mention": "ches",
                "top_score": 0.8,
                "candidates": [
                    {"concept_id": "100", "score": 0.8},
                    {"concept_id": "200", "score": 0.79},
                ],
                "reranking": {
                    "action": "modify_span",
                    "ranked_concept_ids": ["100", "200"],
                    "changed": True,
                    "confidence": "high",
                    "reasoning": "fix boundary",
                    "modified_span": {
                        "new_start": 10,
                        "new_end": 20,
                        "new_mention_text": "chest pain",
                    },
                },
            }
        ]

        df = mentions_to_reranked_dataframe(mentions)
        assert df.iloc[0]["action"] == "modify_span"
        assert df.iloc[0]["rerank_changed_top1"] == False
        assert df.iloc[0]["rerank_changed_any"] == True

    def test_invalid_modify_span_payload_is_guardrailed(self):
        from agentic_reranker.run_reranking import mentions_to_reranked_dataframe

        mentions = [
            {
                "note_id": "n1",
                "start": 10,
                "end": 14,
                "mention": "ches",
                "top_score": 0.8,
                "candidates": [
                    {"concept_id": "100", "score": 0.8},
                    {"concept_id": "200", "score": 0.79},
                ],
                "reranking": {
                    "action": "modify_span",
                    "ranked_concept_ids": ["100", "200"],
                    "changed": True,
                    "confidence": "high",
                    "reasoning": "fix boundary",
                    "modified_span": "bad-payload",
                },
            }
        ]

        df = mentions_to_reranked_dataframe(mentions)
        assert df.iloc[0]["action"] == "rerank"
        assert df.iloc[0]["start"] == 10
        assert df.iloc[0]["end"] == 14
        assert df.iloc[0]["guardrail_applied"] == True
        assert df.iloc[0]["guardrail_reason"] == "invalid_modify_span_payload"


# ============================================================================
# 9. EVAL DIFF TESTS
# ============================================================================


class TestEvalDiff:
    def _make_gold_df(self):
        return pd.DataFrame(
            {
                "note_id": ["n1", "n1", "n1"],
                "start": [0, 10, 20],
                "end": [5, 15, 25],
                "concept_id": ["A", "B", "C"],
                "mention": ["m1", "m2", "m3"],
            }
        )

    def test_correct_delta_computation(self, tmp_path):
        from agentic_reranker.eval_diff import run_diff

        gold = self._make_gold_df()

        # Before: A at rank 1, B at rank 2, C not found
        before = pd.DataFrame(
            {
                "note_id": ["n1", "n1", "n1"],
                "start": [0, 10, 20],
                "end": [5, 15, 25],
                "concept_id": ["A", "X", "Y"],
                "concept_candidates": ["A|X|Y", "X|B|Z", "Y|Z|W"],
            }
        )

        # After: A at rank 1, B at rank 1 (improved!), C at rank 1 (improved!)
        after = pd.DataFrame(
            {
                "note_id": ["n1", "n1", "n1"],
                "start": [0, 10, 20],
                "end": [5, 15, 25],
                "concept_id": ["A", "B", "C"],
                "concept_candidates": ["A|X|Y", "B|X|Z", "C|Y|W"],
            }
        )

        # Save to temp files
        gold_path = tmp_path / "gold.csv"
        before_path = tmp_path / "before.csv"
        after_path = tmp_path / "after.csv"
        output_path = tmp_path / "report.json"

        gold.to_csv(gold_path, index=False)
        before.to_csv(before_path, index=False)
        after.to_csv(after_path, index=False)

        report = run_diff(before_path, after_path, gold_path, output_path)

        # Before: recall@1 = 1/3 (only A), After: recall@1 = 3/3 (all correct)
        assert report["metrics_before"]["recall_at_1"] == pytest.approx(1 / 3, abs=0.01)
        assert report["metrics_after"]["recall_at_1"] == pytest.approx(3 / 3, abs=0.01)
        assert report["deltas"]["recall_at_1"] > 0

    def test_per_mention_classification(self, tmp_path):
        from agentic_reranker.eval_diff import run_diff

        gold = self._make_gold_df()

        # Before: A@1, B@2, C@1
        before = pd.DataFrame(
            {
                "note_id": ["n1", "n1", "n1"],
                "start": [0, 10, 20],
                "end": [5, 15, 25],
                "concept_id": ["A", "X", "C"],
                "concept_candidates": ["A|X", "X|B", "C|Z"],
            }
        )

        # After: A@1 (unchanged), B@1 (improved), C@2 (degraded!)
        after = pd.DataFrame(
            {
                "note_id": ["n1", "n1", "n1"],
                "start": [0, 10, 20],
                "end": [5, 15, 25],
                "concept_id": ["A", "B", "Z"],
                "concept_candidates": ["A|X", "B|X", "Z|C"],
            }
        )

        gold_path = tmp_path / "gold.csv"
        before_path = tmp_path / "before.csv"
        after_path = tmp_path / "after.csv"

        gold.to_csv(gold_path, index=False)
        before.to_csv(before_path, index=False)
        after.to_csv(after_path, index=False)

        report = run_diff(before_path, after_path, gold_path)

        assert report["per_mention_summary"]["improved"] >= 1
        assert report["per_mention_summary"]["degraded"] >= 1
        assert report["per_mention_summary"]["unchanged"] >= 1


# ============================================================================
# 10. SYSTEM PROMPT TESTS
# ============================================================================


class TestSystemPrompt:
    def test_contains_annotation_guidelines(self):
        from agentic_reranker.agent import build_system_prompt

        prompt = build_system_prompt()
        # Should contain content from annotation guidelines
        assert len(prompt) > 500  # Non-trivial length

    def test_contains_entity_category_definitions(self):
        from agentic_reranker.agent import build_system_prompt

        prompt = build_system_prompt()
        # Reranking principles mention entity categories
        assert "entity category" in prompt.lower() or "semantic tag" in prompt.lower()

    def test_contains_submit_reranking_instruction(self):
        from agentic_reranker.agent import build_system_prompt

        prompt = build_system_prompt()
        assert "submit_reranking" in prompt

    def test_contains_reranking_principles(self):
        from agentic_reranker.agent import build_system_prompt

        prompt = build_system_prompt()
        assert "rerank" in prompt.lower()
        assert "specificity" in prompt.lower()

    def test_no_external_tool_references(self):
        """System prompt should not reference external SNOMED tools."""
        from agentic_reranker.agent import build_system_prompt

        prompt = build_system_prompt()
        assert "get_concept_details" not in prompt
        assert "search_snomed_by_term" not in prompt
        assert "get_clinical_context" not in prompt

    def test_mentions_enrichment_data(self):
        """System prompt should tell the agent about enrichment data."""
        from agentic_reranker.agent import build_system_prompt

        prompt = build_system_prompt()
        assert "synonym" in prompt.lower()
        assert "definition" in prompt.lower()
        assert "parent" in prompt.lower()

    def test_custom_guidelines_dir(self, tmp_path):
        from agentic_reranker.agent import build_system_prompt
        from agentic_reranker.guidelines import GUIDELINE_FILES

        # Create a minimal guideline file
        (tmp_path / GUIDELINE_FILES[0]).write_text("# Custom Guidelines\nTest content")

        prompt = build_system_prompt(guidelines_dir=tmp_path)
        assert "Custom Guidelines" in prompt
        assert "Test content" in prompt

    def test_contains_drop_and_modify_span(self):
        from agentic_reranker.agent import build_system_prompt

        prompt = build_system_prompt()
        assert "drop" in prompt.lower()
        assert "modify_span" in prompt.lower() or "modify span" in prompt.lower()

    def test_system_prompt_capped_to_max_chars(self):
        from agentic_reranker.agent import build_system_prompt

        prompt = build_system_prompt(max_chars=20000)
        assert len(prompt) <= 20000


# ============================================================================
# 11. VALIDATE RANKING HELPER TESTS
# ============================================================================


class TestValidateRanking:
    def test_no_change_when_complete(self):
        from agentic_reranker.agent import _validate_ranking

        result = _validate_ranking(["A", "B", "C"], ["A", "B", "C"])
        assert result == ["A", "B", "C"]

    def test_missing_ids_appended(self):
        from agentic_reranker.agent import _validate_ranking

        result = _validate_ranking(["B"], ["A", "B", "C"])
        assert result == ["B", "A", "C"]

    def test_new_concepts_preserved(self):
        from agentic_reranker.agent import _validate_ranking

        result = _validate_ranking(["X", "A", "B", "C"], ["A", "B", "C"])
        assert result == ["X", "A", "B", "C"]

    def test_empty_ranking_gets_all_originals(self):
        from agentic_reranker.agent import _validate_ranking

        result = _validate_ranking([], ["A", "B", "C"])
        assert result == ["A", "B", "C"]

    def test_reordered_preserved(self):
        from agentic_reranker.agent import _validate_ranking

        result = _validate_ranking(["C", "A", "B"], ["A", "B", "C"])
        assert result == ["C", "A", "B"]


# ============================================================================
# 12. AUGMENTED TOOL SCHEMA TESTS
# ============================================================================


class TestAugmentedToolSchema:
    def test_action_field_exists(self):
        from agentic_reranker.tools import SUBMIT_RERANKING_TOOL

        schema = SUBMIT_RERANKING_TOOL["input_schema"]
        assert "action" in schema["properties"]
        assert schema["properties"]["action"]["enum"] == ["rerank", "drop", "modify_span"]

    def test_modified_span_schema(self):
        from agentic_reranker.tools import SUBMIT_RERANKING_TOOL

        schema = SUBMIT_RERANKING_TOOL["input_schema"]
        assert "modified_span" in schema["properties"]
        ms = schema["properties"]["modified_span"]
        assert ms["type"] == "object"
        assert "new_start" in ms["properties"]
        assert "new_end" in ms["properties"]
        assert "new_mention_text" in ms["properties"]

    def test_drop_reason_schema(self):
        from agentic_reranker.tools import SUBMIT_RERANKING_TOOL

        schema = SUBMIT_RERANKING_TOOL["input_schema"]
        assert "drop_reason" in schema["properties"]
        assert "not_a_clinical_entity" in schema["properties"]["drop_reason"]["enum"]
        assert "span_detection_error" in schema["properties"]["drop_reason"]["enum"]

    def test_action_is_required(self):
        from agentic_reranker.tools import SUBMIT_RERANKING_TOOL

        schema = SUBMIT_RERANKING_TOOL["input_schema"]
        assert "action" in schema["required"]


# ============================================================================
# 13. DROP ACTION TESTS
# ============================================================================


class TestDropAction:
    def test_handler_returns_drop_status(self):
        from agentic_reranker.tools import RerankingToolHandlers

        handlers = RerankingToolHandlers()
        result = handlers.submit_reranking(
            action="drop",
            drop_reason="not_a_clinical_entity",
            confidence="high",
            reasoning="This is punctuation, not a clinical entity",
        )
        assert result["status"] == "dropped"
        assert result["action"] == "drop"
        assert result["drop_reason"] == "not_a_clinical_entity"

    def test_drop_without_reason_returns_error(self):
        from agentic_reranker.tools import RerankingToolHandlers

        handlers = RerankingToolHandlers()
        result = handlers.submit_reranking(
            action="drop",
            confidence="high",
            reasoning="test",
        )
        assert "error" in result

    @pytest.mark.asyncio
    async def test_agent_returns_dropped_result(self):
        from agentic_reranker.agent import RerankingAgent, RerankingResult
        from agentic_reranker.config import RerankerConfig

        config = RerankerConfig(backend="anthropic")
        agent = RerankingAgent(config=config)

        agent.backend = _make_mock_backend([
            (
                "tool_use",
                [
                    {
                        "type": "tool_use",
                        "id": "call_1",
                        "name": "submit_reranking",
                        "input": {
                            "action": "drop",
                            "drop_reason": "span_detection_error",
                            "confidence": "high",
                            "reasoning": "This is a partial word",
                        },
                    },
                ],
            )
        ])

        input_data = _make_reranking_input()
        result = await agent.rerank(input_data)

        assert result.action == "drop"
        assert result.dropped is True
        assert result.drop_reason == "span_detection_error"
        assert result.ranked_concept_ids == []

    def test_dropped_mention_in_dataframe(self):
        from agentic_reranker.run_reranking import mentions_to_reranked_dataframe

        mentions = [
            {
                "note_id": "n1",
                "start": 0,
                "end": 5,
                "mention": "test",
                "top_score": 0.9,
                "candidates": [{"concept_id": "AAA"}, {"concept_id": "BBB"}],
                "reranking": {
                    "ranked_concept_ids": [],
                    "confidence": "high",
                    "reasoning": "not an entity",
                    "turns_used": 1,
                    "tools_called": ["submit_reranking"],
                    "original_top1": "AAA",
                    "reranked_top1": None,
                    "changed": True,
                    "action": "drop",
                    "dropped": True,
                    "drop_reason": "not_a_clinical_entity",
                    "modified_span": None,
                },
            }
        ]

        df = mentions_to_reranked_dataframe(mentions)
        assert df.iloc[0]["concept_id"] == ""
        assert df.iloc[0]["action"] == "drop"
        assert df.iloc[0]["drop_reason"] == "not_a_clinical_entity"


# ============================================================================
# 14. MODIFY SPAN TESTS
# ============================================================================


class TestModifySpan:
    @pytest.mark.asyncio
    async def test_agent_returns_modified_span_result(self):
        from agentic_reranker.agent import RerankingAgent, RerankingResult
        from agentic_reranker.config import RerankerConfig

        config = RerankerConfig(backend="anthropic")
        agent = RerankingAgent(config=config)

        agent.backend = _make_mock_backend([
            (
                "tool_use",
                [
                    {
                        "type": "tool_use",
                        "id": "call_1",
                        "name": "submit_reranking",
                        "input": {
                            "action": "modify_span",
                            "ranked_concept_ids": ["100", "200", "300"],
                            "confidence": "high",
                            "reasoning": "Span was truncated",
                            "modified_span": {
                                "new_start": 22,
                                "new_end": 32,
                                "new_mention_text": "chest pain",
                            },
                        },
                    },
                ],
            )
        ])

        input_data = _make_reranking_input()
        result = await agent.rerank(input_data)

        assert result.action == "modify_span"
        assert result.modified_span is not None
        assert result.modified_span["new_start"] == 22
        assert result.modified_span["new_end"] == 32
        assert result.modified_span["new_mention_text"] == "chest pain"
        assert result.ranked_concept_ids == ["100", "200", "300"]

    @pytest.mark.asyncio
    async def test_agent_handles_malformed_modified_span_payload(self):
        from agentic_reranker.agent import RerankingAgent
        from agentic_reranker.config import RerankerConfig

        config = RerankerConfig(backend="anthropic")
        agent = RerankingAgent(config=config)

        agent.backend = _make_mock_backend([
            (
                "tool_use",
                [
                    {
                        "type": "tool_use",
                        "id": "call_1",
                        "name": "submit_reranking",
                        "input": {
                            "action": "modify_span",
                            "ranked_concept_ids": ["100", "200", "300"],
                            "confidence": "medium",
                            "reasoning": "Span payload malformed",
                            "modified_span": "new_start=25,new_end=35",
                        },
                    },
                ],
            )
        ])

        input_data = _make_reranking_input()
        result = await agent.rerank(input_data)

        assert result.action == "modify_span"
        assert result.modified_span is None
        assert result.ranked_concept_ids == ["100", "200", "300"]

    @pytest.mark.asyncio
    async def test_agent_drops_modified_span_when_text_mismatches_note(self):
        from agentic_reranker.agent import RerankingAgent
        from agentic_reranker.config import RerankerConfig

        config = RerankerConfig(backend="anthropic")
        agent = RerankingAgent(config=config)

        agent.backend = _make_mock_backend([
            (
                "tool_use",
                [
                    {
                        "type": "tool_use",
                        "id": "call_1",
                        "name": "submit_reranking",
                        "input": {
                            "action": "modify_span",
                            "ranked_concept_ids": ["100", "200", "300"],
                            "confidence": "high",
                            "reasoning": "Span was corrected",
                            "modified_span": {
                                "new_start": 25,
                                "new_end": 35,
                                "new_mention_text": "not the note text",
                            },
                        },
                    },
                ],
            )
        ])

        input_data = _make_reranking_input()
        result = await agent.rerank(input_data)

        assert result.action == "modify_span"
        assert result.modified_span is None
        assert result.changed is False

    def test_modify_span_handler_requires_fields(self):
        from agentic_reranker.tools import RerankingToolHandlers

        handlers = RerankingToolHandlers()

        # Missing modified_span
        result = handlers.submit_reranking(
            action="modify_span",
            ranked_concept_ids=["100"],
            confidence="high",
            reasoning="test",
        )
        assert "error" in result

        # Missing ranked_concept_ids
        result = handlers.submit_reranking(
            action="modify_span",
            modified_span={"new_start": 0, "new_end": 5, "new_mention_text": "test"},
            confidence="high",
            reasoning="test",
        )
        assert "error" in result

    def test_modified_span_in_dataframe(self):
        from agentic_reranker.run_reranking import mentions_to_reranked_dataframe

        mentions = [
            {
                "note_id": "n1",
                "start": 0,
                "end": 4,
                "mention": "ches",
                "top_score": 0.85,
                "candidates": [{"concept_id": "100"}, {"concept_id": "200"}],
                "reranking": {
                    "ranked_concept_ids": ["100", "200"],
                    "confidence": "high",
                    "reasoning": "Span was truncated",
                    "turns_used": 1,
                    "tools_called": ["submit_reranking"],
                    "original_top1": "100",
                    "reranked_top1": "100",
                    "changed": True,
                    "action": "modify_span",
                    "dropped": False,
                    "drop_reason": None,
                    "modified_span": {
                        "new_start": 0,
                        "new_end": 10,
                        "new_mention_text": "chest pain",
                    },
                },
            }
        ]

        df = mentions_to_reranked_dataframe(mentions)
        assert df.iloc[0]["start"] == 0
        assert df.iloc[0]["end"] == 10
        assert df.iloc[0]["mention"] == "chest pain"
        assert df.iloc[0]["action"] == "modify_span"
        assert df.iloc[0]["original_start"] == 0
        assert df.iloc[0]["original_end"] == 4
        assert df.iloc[0]["original_mention"] == "ches"


# ============================================================================
# 15. PROMPT FILE LOADING TESTS
# ============================================================================


class TestPromptFileLoading:
    def test_load_template(self):
        from agentic_reranker.prompts import load_prompt_template

        template = load_prompt_template("system_prompt")
        assert isinstance(template, str)
        assert len(template) > 100
        assert "{guidelines_text}" in template
        assert "{policies_text}" in template

    def test_missing_template_raises(self):
        from agentic_reranker.prompts import load_prompt_template

        with pytest.raises(FileNotFoundError, match="Prompt template not found"):
            load_prompt_template("nonexistent_prompt")

    def test_build_system_prompt_uses_file(self):
        from agentic_reranker.agent import build_system_prompt

        prompt = build_system_prompt()
        # Should contain content from the file-based template
        assert "submit_reranking" in prompt
        assert "drop" in prompt.lower()
        assert "modify_span" in prompt.lower() or "modify span" in prompt.lower()

    def test_system_prompt_mentions_drop_and_modify(self):
        from agentic_reranker.prompts import load_prompt_template

        template = load_prompt_template("system_prompt")
        assert "DROP" in template
        assert "MODIFY SPAN" in template or "modify_span" in template

    def test_user_template_has_placeholders(self):
        from agentic_reranker.prompts import load_prompt_template

        template = load_prompt_template("user_prompt")
        assert "{mention}" in template
        assert "{note_id}" in template
        assert "{candidates_text}" in template
        assert "{n_candidates}" in template

    def test_custom_prompts_dir(self, tmp_path):
        from agentic_reranker.prompts import load_prompt_template

        (tmp_path / "custom_prompt.md").write_text("Hello {name}!")
        template = load_prompt_template("custom_prompt", prompts_dir=tmp_path)
        assert template == "Hello {name}!"


# ============================================================================
# 16. BACKWARD COMPATIBILITY TESTS
# ============================================================================


class TestBackwardCompatibility:
    @pytest.mark.asyncio
    async def test_rerank_action_produces_same_structure(self):
        """action='rerank' should produce the same result structure as before."""
        from agentic_reranker.agent import RerankingAgent, RerankingResult
        from agentic_reranker.config import RerankerConfig

        config = RerankerConfig(backend="anthropic")
        agent = RerankingAgent(config=config)

        agent.backend = _make_mock_backend([
            (
                "tool_use",
                [
                    {
                        "type": "tool_use",
                        "id": "call_1",
                        "name": "submit_reranking",
                        "input": {
                            "action": "rerank",
                            "ranked_concept_ids": ["100", "200", "300"],
                            "confidence": "high",
                            "reasoning": "Original order is correct",
                        },
                    },
                ],
            )
        ])

        input_data = _make_reranking_input()
        result = await agent.rerank(input_data)

        assert result.action == "rerank"
        assert result.dropped is False
        assert result.drop_reason is None
        assert result.modified_span is None
        assert result.ranked_concept_ids == ["100", "200", "300"]
        assert result.confidence == "high"
        assert result.turns_used == 1

    def test_output_dataframe_backward_compatible(self):
        """Rerank action output should have all original columns."""
        from agentic_reranker.run_reranking import mentions_to_reranked_dataframe

        mentions = [
            {
                "note_id": "n1",
                "start": 0,
                "end": 5,
                "mention": "test",
                "top_score": 0.9,
                "candidates": [{"concept_id": "AAA"}, {"concept_id": "BBB"}],
                "reranking": {
                    "ranked_concept_ids": ["AAA", "BBB"],
                    "confidence": "high",
                    "reasoning": "test",
                    "turns_used": 1,
                    "tools_called": [],
                    "original_top1": "AAA",
                    "reranked_top1": "AAA",
                    "changed": False,
                    "action": "rerank",
                    "dropped": False,
                    "drop_reason": None,
                    "modified_span": None,
                },
            }
        ]

        df = mentions_to_reranked_dataframe(mentions)
        # Original columns still present
        assert "note_id" in df.columns
        assert "concept_id" in df.columns
        assert "concept_candidates" in df.columns
        assert "was_reranked" in df.columns
        assert "rerank_changed_top1" in df.columns
        # New column
        assert "action" in df.columns
        assert df.iloc[0]["action"] == "rerank"


# ============================================================================
# 17. INSIGHT TOOL TESTS
# ============================================================================


class TestInsightTool:
    def test_submit_insight_schema(self):
        from agentic_reranker.tools import SUBMIT_INSIGHT_TOOL

        schema = SUBMIT_INSIGHT_TOOL["input_schema"]
        assert "error_type" in schema["properties"]
        assert "root_cause" in schema["properties"]
        assert "policy" in schema["properties"]
        assert "policy_category" in schema["properties"]
        assert "confidence" in schema["properties"]
        assert "reasoning" in schema["properties"]

    def test_submit_insight_handler(self):
        from agentic_reranker.tools import TuningToolHandlers

        handlers = TuningToolHandlers()
        result = handlers.submit_insight(
            error_type="wrong_concept",
            root_cause="Semantic tag mismatch",
            policy="When mention is a procedure, prefer procedure semantic tag",
            policy_category="semantic_tag",
            confidence="high",
            reasoning="The mention describes a procedure but was mapped to a finding",
        )
        assert result["status"] == "insight_recorded"
        assert result["error_type"] == "wrong_concept"
        assert result["policy_category"] == "semantic_tag"

    def test_tuning_handler_unknown_tool(self):
        from agentic_reranker.tools import TuningToolHandlers

        handlers = TuningToolHandlers()
        result = handlers.execute("unknown_tool", {})
        assert "error" in result


# ============================================================================
# 18. POLICY INJECTION TESTS
# ============================================================================


class TestPolicyInjection:
    def test_policies_path_loads_json(self, tmp_path):
        from agentic_reranker.agent import _load_policies_text

        policies = {
            "policies": [
                {
                    "id": "p001",
                    "category": "semantic_tag",
                    "rule": "Prefer procedure tag for procedure mentions",
                    "frequency": 10,
                    "examples": ["surgery", "operation"],
                }
            ]
        }
        policies_path = tmp_path / "policies.json"
        policies_path.write_text(json.dumps(policies))

        text = _load_policies_text(policies_path)
        assert "p001" in text
        assert "Prefer procedure tag" in text
        assert "semantic_tag" in text

    def test_no_policies_returns_empty(self):
        from agentic_reranker.agent import _load_policies_text

        assert _load_policies_text(None) == ""
        assert _load_policies_text(Path("/nonexistent/path.json")) == ""

    def test_policies_injected_into_system_prompt(self, tmp_path):
        from agentic_reranker.agent import build_system_prompt

        policies = {
            "policies": [
                {
                    "id": "p042",
                    "category": "abbreviation",
                    "rule": "Map lab abbreviations to substance concepts",
                    "frequency": 8,
                }
            ]
        }
        policies_path = tmp_path / "policies.json"
        policies_path.write_text(json.dumps(policies))

        prompt = build_system_prompt(policies_path=policies_path)
        assert "p042" in prompt
        assert "Map lab abbreviations to substance concepts" in prompt

    def test_empty_policies_json(self, tmp_path):
        from agentic_reranker.agent import _load_policies_text

        policies_path = tmp_path / "empty.json"
        policies_path.write_text('{"policies": []}')

        text = _load_policies_text(policies_path)
        assert text == ""

    def test_malformed_json_returns_empty(self, tmp_path):
        from agentic_reranker.agent import _load_policies_text

        policies_path = tmp_path / "bad.json"
        policies_path.write_text("not json")

        text = _load_policies_text(policies_path)
        assert text == ""


# ============================================================================
# 19. EVAL DIFF DROP/SPAN CLASSIFICATION TESTS
# ============================================================================


class TestEvalDiffDropClassification:
    def test_classify_drops_correct(self):
        from agentic_reranker.eval_diff import classify_drops

        after = pd.DataFrame({
            "note_id": ["n1", "n1"],
            "start": [0, 10],
            "end": [5, 15],
            "action": ["drop", "rerank"],
            "drop_reason": ["not_a_clinical_entity", ""],
        })
        gold = pd.DataFrame({
            "note_id": ["n1"],
            "start": [10],
            "end": [15],
            "concept_id": ["C"],
        })

        result = classify_drops(after, gold)
        assert result["correct_drops"] == 1  # (n1, 0, 5) not in gold
        assert result["incorrect_drops"] == 0

    def test_classify_drops_incorrect(self):
        from agentic_reranker.eval_diff import classify_drops

        after = pd.DataFrame({
            "note_id": ["n1"],
            "start": [10],
            "end": [15],
            "action": ["drop"],
            "drop_reason": ["not_a_clinical_entity"],
        })
        gold = pd.DataFrame({
            "note_id": ["n1"],
            "start": [10],
            "end": [15],
            "concept_id": ["C"],
        })

        result = classify_drops(after, gold)
        assert result["correct_drops"] == 0
        assert result["incorrect_drops"] == 1  # (n1, 10, 15) IS in gold

    def test_classify_span_modifications(self):
        from agentic_reranker.eval_diff import classify_span_modifications

        after = pd.DataFrame({
            "note_id": ["n1"],
            "start": [0],
            "end": [10],
            "action": ["modify_span"],
            "original_start": [0],
            "original_end": [4],
        })
        gold = pd.DataFrame({
            "note_id": ["n1"],
            "start": [0],
            "end": [10],
            "concept_id": ["C"],
        })

        result = classify_span_modifications(after, gold)
        assert result["correct_mods"] == 1  # new span matches gold
        assert result["incorrect_mods"] == 0


# ============================================================================
# 17. EXPERIMENT FRAMEWORK UNIFICATION TESTS
# ============================================================================


class TestUnifiedExperimentFramework:
    def test_slugify_experiment_name(self):
        from agentic_reranker.run_experiment import _slugify_experiment_name

        assert _slugify_experiment_name("sonnet4 baseline") == "sonnet4_baseline"
        assert _slugify_experiment_name("A/B:trial#1") == "A_B_trial_1"
        assert _slugify_experiment_name("___") == "experiment"

    def test_resolve_original_pred_path_is_stable(self, tmp_path):
        from agentic_reranker.run_experiment import _resolve_original_pred_path

        input_path = tmp_path / "predictions.csv"
        results_dir = tmp_path / "results"

        path1 = _resolve_original_pred_path(input_path, results_dir)
        path2 = _resolve_original_pred_path(input_path, results_dir)
        assert path1 == path2
        assert path1.name.endswith("_original_predictions_eval.csv")

    def test_build_experiment_kwargs_merges_defaults_and_paths(self):
        from agentic_reranker.run_experiment_suite import _build_experiment_kwargs

        defaults = {
            "input_path": "research/results/reranked/test_predictions_enriched_subset.csv",
            "gold_path": "data/test-set-gold-annotations/test_annotations_cleaned.csv",
            "original_pred_path": "research/results/reranked/shared_original_predictions_eval.csv",
            "backend": "anthropic",
            "model": "claude-sonnet-4-20250514",
            "n": 200,
        }
        experiment = {
            "name": "my run",
            "n": 50,
            "offset": 25,
            "unexpected_field": "ignored",
        }

        name, kwargs = _build_experiment_kwargs(defaults, experiment, index=1)
        assert name == "my run"
        assert kwargs["n"] == 50  # experiment override
        assert kwargs["offset"] == 25
        assert kwargs["backend"] == "anthropic"
        assert kwargs["model"] == "claude-sonnet-4-20250514"
        assert kwargs["experiment_name"] == "my_run"
        assert isinstance(kwargs["input_path"], Path)
        assert isinstance(kwargs["gold_path"], Path)
        assert isinstance(kwargs["original_pred_path"], Path)
        assert "unexpected_field" not in kwargs

    def test_load_suite_requires_experiments_list(self, tmp_path):
        from agentic_reranker.run_experiment_suite import _load_suite

        bad = tmp_path / "bad_suite.json"
        bad.write_text(json.dumps({"name": "bad"}), encoding="utf-8")
        with pytest.raises(ValueError, match="experiments"):
            _load_suite(bad)

        good = tmp_path / "good_suite.json"
        good.write_text(
            json.dumps({"name": "ok", "experiments": [{"name": "e1"}]}),
            encoding="utf-8",
        )
        loaded = _load_suite(good)
        assert loaded["name"] == "ok"
        assert isinstance(loaded["experiments"], list)
