"""Prompt template loader for the Agentic Reranker.

Loads markdown prompt templates from the prompts/ directory and supports
{placeholder} substitution.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

_DEFAULT_PROMPTS_DIR = Path(__file__).parent / "prompts"


def load_prompt_template(
    name: str,
    prompts_dir: Optional[Path] = None,
) -> str:
    """Load a prompt template from a markdown file.

    Args:
        name: Template name (without .md extension).
            E.g. "system_prompt", "user_prompt", "tuning_system_prompt".
        prompts_dir: Override path to prompts directory.
            Defaults to the prompts/ directory next to this file.

    Returns:
        The template string with {placeholder} markers intact.

    Raises:
        FileNotFoundError: If the template file doesn't exist.
    """
    pdir = prompts_dir or _DEFAULT_PROMPTS_DIR
    filepath = pdir / f"{name}.md"

    if not filepath.exists():
        raise FileNotFoundError(
            f"Prompt template not found: {filepath}\n"
            f"Available templates in {pdir}: "
            f"{[f.stem for f in pdir.glob('*.md')] if pdir.exists() else '(directory not found)'}"
        )

    return filepath.read_text(encoding="utf-8")
