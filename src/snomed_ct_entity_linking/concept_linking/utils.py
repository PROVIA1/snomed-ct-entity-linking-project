"""
Shared utilities for concept linking.

Contains common constants and functions used across embedder, linker, and indexing.
"""

import numpy as np
import torch

from snomed_ct_entity_linking.config import get_config

# Entity markers for KRISSBERT
ENT_START = "<ENT>"
ENT_END = "</ENT>"

# Type mapping for semantic filtering
TYPE_TO_PARENT = {
    "procedure": "procedure",
    "regime/therapy": "procedure",
    "Procedure": "procedure",
    "Regime/therapy": "procedure",
    "body structure": "body structure",
    "morphologic abnormality": "body structure",
    "cell structure": "body structure",
    "Body structure": "body structure",
    "Morphologic abnormality": "body structure",
    "Cell structure": "body structure",
    "finding": "finding",
    "disorder": "finding",
    "clinical finding": "finding",
    "Finding": "finding",
    "Disorder": "finding",
    "Clinical finding": "finding",
}

VALID_PARENT_TYPES = {"procedure", "body structure", "finding"}


def wrap_with_markers(text: str) -> str:
    """Wrap text with entity markers."""
    return f"{ENT_START} {text} {ENT_END}"


def build_query(
    mention: str,
    left_context: str = "",
    right_context: str = "",
) -> str:
    """
    Build KRISSBERT-style query with entity markers and context.

    Args:
        mention: The mention text to wrap with markers
        left_context: Context before the mention
        right_context: Context after the mention

    Returns:
        Formatted query string with entity markers
    """
    parts = []
    if left_context:
        parts.append(left_context)
    parts.append(f"{ENT_START} {mention} {ENT_END}")
    if right_context:
        parts.append(right_context)
    return " ".join(parts)


def extract_context_window(
    text: str,
    start: int,
    end: int,
    window_words: int = 10,
) -> tuple[str, str, str]:
    """
    Extract context window around a mention.

    Args:
        text: Full document text
        start: Start offset of mention
        end: End offset of mention
        window_words: Number of words on each side

    Returns:
        (left_context, mention, right_context)
    """
    if not text or start < 0 or end > len(text):
        return "", "", ""

    mention = text[start:end]

    left_text = text[:start]
    left_words = left_text.split()
    left_context = " ".join(left_words[-window_words:]) if left_words else ""

    right_text = text[end:]
    right_words = right_text.split()
    right_context = " ".join(right_words[:window_words]) if right_words else ""

    return left_context, mention, right_context


def get_device(device: str | None = None) -> torch.device:
    """
    Get the torch device for inference.

    Auto-detects if device is None, preferring CUDA > MPS > CPU.

    Args:
        device: Device string ('cuda', 'mps', 'cpu') or None for auto-detect

    Returns:
        torch.device instance
    """
    if device is None:
        device = get_config().processing.device

    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    return torch.device(device)


def add_entity_markers_to_tokenizer(tokenizer, model=None) -> bool:
    """
    Add <ENT> and </ENT> special tokens to tokenizer if not present.

    Args:
        tokenizer: HuggingFace tokenizer
        model: Optional model to resize embeddings

    Returns:
        True if tokens were added, False if already present
    """
    special_tokens = [ENT_START, ENT_END]
    existing = set(tokenizer.get_vocab().keys())
    to_add = [t for t in special_tokens if t not in existing]

    if to_add:
        tokenizer.add_special_tokens({"additional_special_tokens": to_add})
        if model is not None:
            model.resize_token_embeddings(len(tokenizer))
        return True
    return False


def get_parent_type(type_str: str | None) -> str | None:
    """Map a semantic type string to its parent category."""
    if type_str is None:
        return None
    if isinstance(type_str, float):
        return None
    type_str = str(type_str).strip()
    if not type_str or type_str.lower() in {"nan", "none", "null", ""}:
        return None

    # Direct lookup
    parent = TYPE_TO_PARENT.get(type_str)
    if parent:
        return parent

    # Case-insensitive lookup
    parent = TYPE_TO_PARENT.get(type_str.lower())
    if parent:
        return parent

    # Partial match
    type_lower = type_str.lower()
    for key, value in TYPE_TO_PARENT.items():
        if key.lower() in type_lower or type_lower in key.lower():
            return value

    return None


def get_filter_types_for_parent(parent_type: str) -> list[str] | None:
    """Get the list of semantic_tag values to filter on for a parent type."""
    if parent_type == "procedure":
        return ["procedure", "regime/therapy"]
    elif parent_type == "body structure":
        return ["body structure", "morphologic abnormality", "cell structure"]
    elif parent_type == "finding":
        return ["finding", "disorder"]
    return None
