"""Tool definitions and handlers for the Agentic Reranker.

The reranker uses a single tool: submit_reranking.
All candidate information (FSNs, synonyms, definitions, parents, relationships)
is embedded directly in the prompt from the Stage 2 enriched CSV, so no external
SNOMED lookup tools are needed.

The tool supports three actions:
- rerank (default): reorder candidates
- drop: remove this prediction entirely
- modify_span: correct span boundaries and optionally rerank
"""

from __future__ import annotations

from typing import Any


# ============================================================================
# TOOL DEFINITIONS
# ============================================================================

SUBMIT_RERANKING_TOOL = {
    "name": "submit_reranking",
    "description": (
        "Submit your decision for this mention. "
        "You MUST call this tool to complete the task. "
        "Use action='rerank' (default) to reorder candidates, "
        "action='drop' to remove a non-entity prediction, or "
        "action='modify_span' to fix span boundaries."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["rerank", "drop", "modify_span"],
                "description": (
                    "The action to take: 'rerank' to reorder candidates (default, most common), "
                    "'drop' to remove this prediction (not a real entity), "
                    "'modify_span' to correct span boundaries."
                ),
            },
            "ranked_concept_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Concept IDs ordered from best match (first) to worst match (last). "
                    "Required for action='rerank' and action='modify_span'. "
                    "Include ALL candidate concept IDs from the list provided to you."
                ),
            },
            "confidence": {
                "type": "string",
                "enum": ["high", "medium", "low"],
                "description": "Your confidence in this decision.",
            },
            "reasoning": {
                "type": "string",
                "description": "Brief explanation of why you chose this action and ordering.",
            },
            "modified_span": {
                "type": "object",
                "properties": {
                    "new_start": {
                        "type": "integer",
                        "description": "New start character offset in the note text.",
                    },
                    "new_end": {
                        "type": "integer",
                        "description": "New end character offset in the note text.",
                    },
                    "new_mention_text": {
                        "type": "string",
                        "description": (
                            "The corrected mention text. "
                            "MUST match note_text[new_start:new_end]."
                        ),
                    },
                },
                "required": ["new_start", "new_end", "new_mention_text"],
                "description": "Required for action='modify_span'. The corrected span boundaries.",
            },
            "drop_reason": {
                "type": "string",
                "enum": [
                    "not_a_clinical_entity",
                    "span_detection_error",
                    "duplicate_annotation",
                    "other",
                ],
                "description": "Required for action='drop'. Why this prediction should be removed.",
            },
        },
        "required": ["action", "confidence", "reasoning"],
    },
}

RERANKING_TOOL_DEFINITIONS = [SUBMIT_RERANKING_TOOL]


# ============================================================================
# INSIGHT TOOL (for instruction tuning)
# ============================================================================

SUBMIT_INSIGHT_TOOL = {
    "name": "submit_insight",
    "description": (
        "Submit your analysis of a prediction against the gold annotation. "
        "Classify the error type and extract a reusable policy."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "error_type": {
                "type": "string",
                "enum": ["correct", "wrong_concept", "should_drop", "wrong_span", "extra"],
                "description": (
                    "Classification of the prediction: "
                    "'correct' = prediction matches gold, "
                    "'wrong_concept' = right span but wrong concept, "
                    "'should_drop' = this mention should not have been annotated, "
                    "'wrong_span' = span boundaries are incorrect, "
                    "'extra' = prediction has no matching gold annotation."
                ),
            },
            "root_cause": {
                "type": "string",
                "description": "Why the system got this right or wrong.",
            },
            "policy": {
                "type": "string",
                "description": (
                    "A reusable natural language rule that would help a reranking agent "
                    "handle similar cases correctly in the future."
                ),
            },
            "policy_category": {
                "type": "string",
                "enum": [
                    "semantic_tag",
                    "specificity",
                    "abbreviation",
                    "span_boundary",
                    "not_entity",
                    "context_interpretation",
                    "other",
                ],
                "description": "Category of the extracted policy.",
            },
            "confidence": {
                "type": "string",
                "enum": ["high", "medium", "low"],
                "description": "Confidence in your analysis and extracted policy.",
            },
            "reasoning": {
                "type": "string",
                "description": "Detailed reasoning behind your analysis.",
            },
        },
        "required": [
            "error_type",
            "root_cause",
            "policy",
            "policy_category",
            "confidence",
            "reasoning",
        ],
    },
}

TUNING_TOOL_DEFINITIONS = [SUBMIT_INSIGHT_TOOL]


# ============================================================================
# TOOL HANDLERS
# ============================================================================


class RerankingToolHandlers:
    """Handles the submit_reranking tool call."""

    def submit_reranking(self, **kwargs: Any) -> dict[str, Any]:
        """Record the reranking decision.

        Validates required fields based on action type:
        - rerank: requires ranked_concept_ids
        - drop: requires drop_reason
        - modify_span: requires modified_span + ranked_concept_ids
        """
        action = kwargs.get("action", "rerank")
        confidence = kwargs.get("confidence", "medium")
        reasoning = kwargs.get("reasoning", "")
        ranked_concept_ids = kwargs.get("ranked_concept_ids", [])
        modified_span = kwargs.get("modified_span")
        drop_reason = kwargs.get("drop_reason")

        if action == "rerank":
            if not ranked_concept_ids:
                return {
                    "error": (
                        "action='rerank' requires 'ranked_concept_ids' with all "
                        "candidate concept IDs ordered best to worst."
                    )
                }
            return {
                "status": "reranked",
                "action": "rerank",
                "ranked_concept_ids": ranked_concept_ids,
                "confidence": confidence,
                "reasoning": reasoning,
            }

        elif action == "drop":
            if not drop_reason:
                return {
                    "error": (
                        "action='drop' requires 'drop_reason'. "
                        "Choose from: not_a_clinical_entity, span_detection_error, "
                        "duplicate_annotation, other."
                    )
                }
            return {
                "status": "dropped",
                "action": "drop",
                "drop_reason": drop_reason,
                "confidence": confidence,
                "reasoning": reasoning,
            }

        elif action == "modify_span":
            if not modified_span:
                return {
                    "error": (
                        "action='modify_span' requires 'modified_span' with "
                        "new_start, new_end, and new_mention_text."
                    )
                }
            if not ranked_concept_ids:
                return {
                    "error": (
                        "action='modify_span' also requires 'ranked_concept_ids' "
                        "with concept IDs ordered best to worst."
                    )
                }
            return {
                "status": "span_modified",
                "action": "modify_span",
                "ranked_concept_ids": ranked_concept_ids,
                "modified_span": modified_span,
                "confidence": confidence,
                "reasoning": reasoning,
            }

        else:
            return {
                "error": (
                    f"Unknown action '{action}'. "
                    "Use 'rerank', 'drop', or 'modify_span'."
                )
            }

    def execute(self, tool_name: str, tool_input: dict[str, Any]) -> dict[str, Any]:
        """Execute a tool by name."""
        if tool_name == "submit_reranking":
            return self.submit_reranking(**tool_input)

        return {
            "error": (
                f"Unknown tool '{tool_name}'. "
                "The only available tool is 'submit_reranking'. "
                "Please call submit_reranking with your decision."
            )
        }


class TuningToolHandlers:
    """Handles the submit_insight tool call for instruction tuning."""

    def submit_insight(self, **kwargs: Any) -> dict[str, Any]:
        """Record an insight from prediction analysis."""
        return {
            "status": "insight_recorded",
            "error_type": kwargs.get("error_type"),
            "root_cause": kwargs.get("root_cause"),
            "policy": kwargs.get("policy"),
            "policy_category": kwargs.get("policy_category"),
            "confidence": kwargs.get("confidence"),
            "reasoning": kwargs.get("reasoning"),
        }

    def execute(self, tool_name: str, tool_input: dict[str, Any]) -> dict[str, Any]:
        """Execute a tool by name."""
        if tool_name == "submit_insight":
            return self.submit_insight(**tool_input)

        return {
            "error": (
                f"Unknown tool '{tool_name}'. "
                "The only available tool is 'submit_insight'. "
                "Please call submit_insight with your analysis."
            )
        }


def get_reranking_tool_handlers() -> RerankingToolHandlers:
    """Create a new RerankingToolHandlers instance."""
    return RerankingToolHandlers()


def get_tuning_tool_handlers() -> TuningToolHandlers:
    """Create a new TuningToolHandlers instance."""
    return TuningToolHandlers()
