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


def merge_adjacent_spans(
    mentions: list[DetectedMention],
    max_gap: int = 1,
    same_source_only: bool = True,
) -> list[DetectedMention]:
    """
    Merge adjacent or nearly-adjacent spans.

    Useful for combining split mentions that should be one entity.

    Args:
        mentions: List of mentions (should be sorted by start)
        max_gap: Maximum gap between spans to consider for merging
        same_source_only: Only merge spans from the same source

    Returns:
        List with adjacent spans merged
    """
    if not mentions:
        return []

    # Sort by start position
    sorted_mentions = sorted(mentions, key=lambda m: (m.start, m.end))

    merged: list[DetectedMention] = []
    current = sorted_mentions[0]

    for next_mention in sorted_mentions[1:]:
        # Check if should merge
        gap = next_mention.start - current.end

        can_merge = gap <= max_gap
        if same_source_only and current.source != next_mention.source:
            can_merge = False

        if can_merge:
            # Merge: extend current span
            # Take the higher score
            current_score = current.score if current.score is not None else 0.0
            next_score = next_mention.score if next_mention.score is not None else 0.0
            merged_score = max(current_score, next_score)

            # Create merged mention (need to reconstruct due to frozen dataclass)
            # For text, we'd need the original document - use placeholder
            # Caller should update with actual text if needed
            merged_text = current.text

            current = DetectedMention(
                start=current.start,
                end=next_mention.end,
                text=merged_text,  # Caller should update with actual text
                score=merged_score,
                source=current.source,
            )
        else:
            merged.append(current)
            current = next_mention

    merged.append(current)
    return merged
