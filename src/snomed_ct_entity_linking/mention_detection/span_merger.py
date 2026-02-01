"""
Span merging for ensemble mention detection.

Combines predictions from multiple sources (GLiNER, dictionary spotter)
into a single deduplicated list.
"""

from snomed_ct_entity_linking.mention_detection.types import DetectedMention


def merge_spans(
    *span_lists: list[DetectedMention],
    deduplicate: bool = True,
) -> list[DetectedMention]:
    """
    Merge spans from multiple sources.

    Args:
        *span_lists: Variable number of mention lists to merge
        deduplicate: Whether to remove exact duplicates

    Returns:
        Merged list of mentions, sorted by start position
    """
    raise NotImplementedError("TODO: Implement span merging")


def deduplicate_exact(mentions: list[DetectedMention]) -> list[DetectedMention]:
    """
    Remove exact duplicate spans (same start, end).

    Args:
        mentions: List of mentions

    Returns:
        Deduplicated list
    """
    raise NotImplementedError("TODO: Implement exact deduplication")


def deduplicate_overlapping(
    mentions: list[DetectedMention],
    strategy: str = "longest",
) -> list[DetectedMention]:
    """
    Remove overlapping spans using specified strategy.

    Args:
        mentions: List of mentions
        strategy: "longest" (keep longest) or "highest_score" (keep highest score)

    Returns:
        Non-overlapping list
    """
    raise NotImplementedError("TODO: Implement overlap deduplication")
