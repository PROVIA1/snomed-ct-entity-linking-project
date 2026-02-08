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
    # Combine all spans
    all_spans: list[DetectedMention] = []
    for span_list in span_lists:
        all_spans.extend(span_list)

    if not all_spans:
        return []

    # Deduplicate if requested
    if deduplicate:
        all_spans = deduplicate_exact(all_spans)

    # Sort by start position, then by end position
    return sorted(all_spans, key=lambda m: (m.start, m.end))


def deduplicate_exact(mentions: list[DetectedMention]) -> list[DetectedMention]:
    """
    Remove exact duplicate spans (same start, end).

    When duplicates exist, keeps the one with higher score,
    or the first one if scores are equal.

    Args:
        mentions: List of mentions

    Returns:
        Deduplicated list
    """
    if not mentions:
        return []

    # Group by (start, end)
    span_to_best: dict[tuple[int, int], DetectedMention] = {}

    for mention in mentions:
        key = (mention.start, mention.end)
        if key not in span_to_best:
            span_to_best[key] = mention
        else:
            existing = span_to_best[key]
            # Keep the one with higher score
            existing_score = existing.score if existing.score is not None else 0.0
            new_score = mention.score if mention.score is not None else 0.0
            if new_score > existing_score:
                span_to_best[key] = mention

    return list(span_to_best.values())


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
    if not mentions:
        return []

    # Define sort key based on strategy
    if strategy == "highest_score":
        # Higher score first, then longer span, then earlier start
        def sort_key(m: DetectedMention) -> tuple:
            score = m.score if m.score is not None else 0.0
            return (-score, -(m.end - m.start), m.start)
    elif strategy == "longest":
        # Longer span first, then higher score, then earlier start
        def sort_key(m: DetectedMention) -> tuple:
            score = m.score if m.score is not None else 0.0
            return (-(m.end - m.start), -score, m.start)
    else:
        raise ValueError(f"Unknown strategy: {strategy}. Use 'longest' or 'highest_score'")

    sorted_mentions = sorted(mentions, key=sort_key)

    kept: list[DetectedMention] = []
    occupied: set[int] = set()

    for mention in sorted_mentions:
        span_chars = set(range(mention.start, mention.end))
        # Check for overlap
        if span_chars & occupied:
            continue  # Overlaps with a kept span

        kept.append(mention)
        occupied.update(span_chars)

    # Sort by position for output
    return sorted(kept, key=lambda m: (m.start, m.end))
