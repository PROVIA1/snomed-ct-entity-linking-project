"""Load and format annotation guidelines for the reranker system prompt."""

from __future__ import annotations

from pathlib import Path
from typing import Optional


# Default guidelines directory relative to project root
_PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
_DEFAULT_GUIDELINES_DIR = (
    _PROJECT_ROOT
    / "data"
    / "annotation-guidelines-and-resources"
    / "healthcare-text-annotation"
    / "guidelines"
)

# Files to load in order of importance for concept disambiguation
GUIDELINE_FILES = [
    "defining-entity-categories.md",
    "defining-entity-certainty-assessment.md",
    "defining-entity-temporal-assessment.md",
    "defining-entity-subject.md",
    "annotating-rules.md",
    "defining-entity-relations.md",
]


def load_annotation_guidelines(guidelines_dir: Optional[Path] = None) -> str:
    """Load annotation guidelines from markdown files.

    Concatenates guideline files in priority order, separated by headers.
    The result (~7k tokens) is designed to be baked into the system prompt.

    Args:
        guidelines_dir: Override path to guidelines directory.
            Defaults to data/annotation-guidelines-and-resources/
            healthcare-text-annotation/guidelines/

    Returns:
        Formatted string with all annotation guidelines.
    """
    gdir = guidelines_dir or _DEFAULT_GUIDELINES_DIR

    sections = []
    for filename in GUIDELINE_FILES:
        filepath = gdir / filename
        if filepath.exists():
            content = filepath.read_text(encoding="utf-8").strip()
            sections.append(content)

    if not sections:
        return "(No annotation guidelines found)"

    return "\n\n---\n\n".join(sections)
