"""Tool definitions and handlers for the Agentic Reranker.

The reranker uses a single tool: submit_reranking.
All candidate information (FSNs, synonyms, definitions, parents, relationships)
is embedded directly in the prompt from the Stage 2 enriched CSV, so no external
SNOMED lookup tools are needed.
"""

from __future__ import annotations

from typing import Any


# ============================================================================
# TOOL DEFINITIONS
# ============================================================================

SUBMIT_RERANKING_TOOL = {
    "name": "submit_reranking",
    "description": (
        "Submit the final reranked ordering of SNOMED candidate concepts. "
        "You MUST call this tool to complete the reranking task. "
        "Provide concepts ordered from best match to worst match."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "ranked_concept_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Concept IDs ordered from best match (first) to worst match (last). "
                    "Include ALL candidate concept IDs from the list provided to you."
                ),
            },
            "confidence": {
                "type": "string",
                "enum": ["high", "medium", "low"],
                "description": "Your confidence in the reranked ordering.",
            },
            "reasoning": {
                "type": "string",
                "description": "Brief explanation of why you chose this ordering.",
            },
        },
        "required": ["ranked_concept_ids", "confidence", "reasoning"],
    },
}

RERANKING_TOOL_DEFINITIONS = [SUBMIT_RERANKING_TOOL]


# ============================================================================
# TOOL HANDLERS
# ============================================================================


class RerankingToolHandlers:
    """Handles the submit_reranking tool call."""

    def submit_reranking(
        self,
        ranked_concept_ids: list[str],
        confidence: str,
        reasoning: str,
    ) -> dict[str, Any]:
        """Record the reranking decision."""
        return {
            "status": "reranked",
            "ranked_concept_ids": ranked_concept_ids,
            "confidence": confidence,
            "reasoning": reasoning,
        }

    def execute(self, tool_name: str, tool_input: dict[str, Any]) -> dict[str, Any]:
        """Execute a tool by name."""
        if tool_name == "submit_reranking":
            return self.submit_reranking(**tool_input)

        return {
            "error": (
                f"Unknown tool '{tool_name}'. "
                "The only available tool is 'submit_reranking'. "
                "Please call submit_reranking with your reranked ordering."
            )
        }


def get_reranking_tool_handlers() -> RerankingToolHandlers:
    """Create a new RerankingToolHandlers instance."""
    return RerankingToolHandlers()
