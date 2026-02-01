"""
Blacklist management for mention filtering.

The blacklist contains low-precision terms that should be filtered out
to reduce false positives.
"""

import json
from pathlib import Path


def load_blacklist(path: str | Path) -> set[str]:
    """
    Load blacklist terms from a JSON file.

    Supports two formats:
    - List: ["term1", "term2", ...]
    - Dict: {"blacklist": ["term1", "term2", ...]}

    Args:
        path: Path to blacklist JSON file

    Returns:
        Set of lowercase blacklist terms
    """
    path = Path(path)

    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        return {term.lower().strip() for term in data}
    elif isinstance(data, dict) and "blacklist" in data:
        return {term.lower().strip() for term in data["blacklist"]}
    else:
        raise ValueError(
            "Invalid blacklist format. Expected list or dict with 'blacklist' key."
        )


def save_blacklist(terms: set[str], path: str | Path) -> None:
    """
    Save blacklist terms to a JSON file.

    Args:
        terms: Set of terms to save
        path: Output path
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(sorted(terms), f, indent=2)
