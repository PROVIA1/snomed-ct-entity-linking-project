"""
Stage 3: Concept ID Verification Agent

This module provides an LLM-based verification layer for SNOMED concept linking.
After Stage 2 returns candidate concepts, this agent verifies and re-ranks them
using reasoning over:
- SNOMED hierarchy and relationships
- Clinical context from the note
- External medical knowledge (web search)

Python Usage:
    # Async usage
    from concept_id_verification_agent import VerificationAgent, VerificationInput

    agent = VerificationAgent()
    result = await agent.verify(VerificationInput(
        mention="chest pain",
        candidates=[{"concept_id": "29857009", "score": 0.95, ...}],
        note_text="Patient presents with chest pain...",
        note_id="note_001",
        start=25,
        end=35
    ))

    # Sync convenience function
    from concept_id_verification_agent import verify_single_sync

    result = verify_single_sync(
        mention="chest pain",
        candidates=[...],
        note_text="Patient presents with chest pain...",
        start=25,
        end=35
    )

CLI Usage:
    # Basic usage with OpenAI
    python run_verification.py \\
        --backend openai \\
        --model gpt-4o-mini \\
        --input path/to/stage2_output.csv \\
        --output path/to/stage3_output.csv

    # Binary mode - only verify close calls (gap < 0.5%)
    python run_verification.py \\
        --backend openai \\
        --model gpt-4o-mini \\
        --input stage2_output.csv \\
        --output verified.csv \\
        --gap-threshold 0.005 \\
        --min-score-cutoff 0.979 \\
        --score-threshold 1.0

    # Test run with 20 verifications
    python run_verification.py \\
        --backend openai \\
        --model gpt-4o-mini \\
        --input stage2_output.csv \\
        --output test_output.csv \\
        --max-verifications 20 \\
        --concurrency 5

    # Using Anthropic Claude
    python run_verification.py \\
        --backend anthropic \\
        --model claude-sonnet-4-20250514 \\
        --input stage2_output.csv \\
        --output verified.csv

    # Using local Ollama
    python run_verification.py \\
        --backend ollama \\
        --model qwen2.5:32b-instruct-q4_K_M \\
        --input stage2_output.csv \\
        --output verified.csv \\
        --concurrency 1

    # Resume from checkpoint (batch processing)
    python run_verification.py \\
        --backend openai \\
        --input stage2_output.csv \\
        --output verified.csv \\
        --batch-size 500 \\
        --start-row 500

Environment Variables:
    OPENAI_API_KEY      - Required for OpenAI backend
    ANTHROPIC_API_KEY   - Required for Anthropic backend
    NVIDIA_API_KEY      - Required for NVIDIA NIM backend
    GEMINI_API_KEY      - Required for Gemini backend
"""

from .agent import (
    VerificationAgent,
    VerificationInput,
    VerificationResult,
    verify_single,
    verify_single_sync,
    DEFAULT_MODEL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_NVIDIA_MODEL,
    DEFAULT_OPENAI_MODEL,
    DEFAULT_GEMINI_MODEL,
)
from .tools import TOOL_DEFINITIONS, get_tool_handlers

__all__ = [
    "VerificationAgent",
    "VerificationInput",
    "VerificationResult",
    "verify_single",
    "verify_single_sync",
    "TOOL_DEFINITIONS",
    "get_tool_handlers",
    "DEFAULT_MODEL",
    "DEFAULT_OLLAMA_MODEL",
    "DEFAULT_NVIDIA_MODEL",
    "DEFAULT_OPENAI_MODEL",
    "DEFAULT_GEMINI_MODEL",
]
