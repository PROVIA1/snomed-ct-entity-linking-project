"""Merge and deduplicate span predictions from multiple sources.

This module provides tools for combining predictions from multiple
detectors (e.g., GLiNER + Aho-Corasick) into a unified set of spans.

Key functions:
- merge_predictions: Combine predictions from multiple sources
- deduplicate_spans: Remove overlapping spans using various strategies
- normalize_prediction_schema: Standardize prediction dict keys
"""

from typing import Literal


def normalize_prediction_schema(
    predictions: list[dict],
    source: str = "",
) -> list[dict]:
    """Normalize prediction schema to consistent keys.

    Ensures all predictions have consistent keys:
    - 'text' (from 'text' or 'mention')
    - 'source' (from parameter if not present)
    - 'graph_type' (defaults to "")

    Args:
        predictions: List of prediction dicts.
        source: Source tag to add if not present (e.g., "gliner").

    Returns:
        List of normalized prediction dicts with consistent keys.
        Empty mentions (after strip) are filtered out.

    Examples:
        >>> preds = [{"note_id": "1", "start": 0, "end": 5, "mention": "test"}]
        >>> normalized = normalize_prediction_schema(preds, source="aho")
        >>> normalized[0]["text"]
        'test'
        >>> normalized[0]["source"]
        'aho'
    """
    normalized = []

    for pred in predictions:
        # Create a copy to avoid mutating input
        result = pred.copy()

        # Handle text/mention column
        if "mention" in result and "text" not in result:
            result["text"] = result["mention"]
        elif "text" not in result:
            result["text"] = ""

        # Get and validate text
        text = result["text"]
        if isinstance(text, str):
            text = text.strip()
        else:
            text = ""

        # Skip empty mentions
        if not text:
            continue

        result["text"] = text

        # Ensure graph_type exists
        if "graph_type" not in result:
            result["graph_type"] = ""

        # Add source if not present
        if "source" not in result or not result["source"]:
            result["source"] = source

        normalized.append(result)

    return normalized


def merge_predictions(
    prediction_sources: list[list[dict]],
    source_names: list[str] | None = None,
) -> list[dict]:
    """Merge predictions from multiple sources into a single list.

    Normalizes schema and tags each prediction with its source.
    Does NOT deduplicate - use deduplicate_spans() after merging.

    Args:
        prediction_sources: List of prediction lists, one per source.
        source_names: Optional names for each source. If None, uses
            "source_0", "source_1", etc.

    Returns:
        Combined list of normalized predictions with source tags.

    Raises:
        ValueError: If source_names length doesn't match prediction_sources.

    Examples:
        >>> gliner_preds = [{"note_id": "1", "start": 0, "end": 5, "text": "fever"}]
        >>> aho_preds = [{"note_id": "1", "start": 10, "end": 15, "text": "cough"}]
        >>> merged = merge_predictions([gliner_preds, aho_preds], ["gliner", "aho"])
        >>> len(merged)
        2
    """
    if source_names is None:
        source_names = [f"source_{i}" for i in range(len(prediction_sources))]

    if len(source_names) != len(prediction_sources):
        raise ValueError(
            f"source_names length ({len(source_names)}) must match "
            f"prediction_sources length ({len(prediction_sources)})"
        )

    merged = []
    for predictions, source in zip(prediction_sources, source_names):
        normalized = normalize_prediction_schema(predictions, source=source)
        merged.extend(normalized)

    return merged


def deduplicate_spans(
    spans: list[dict],
    strategy: Literal["longest_wins", "highest_score"] = "longest_wins",
) -> tuple[list[dict], int]:
    """Remove overlapping spans using the specified strategy.

    Strategies:
    - "longest_wins": Keep longer spans, break ties by earlier start position.
    - "highest_score": Keep highest scoring spans (requires 'score' key).

    Args:
        spans: List of span dicts with note_id, start, end keys.
        strategy: Deduplication strategy (default: "longest_wins").

    Returns:
        Tuple of (deduplicated spans sorted by note_id/start/end, removed count).

    Raises:
        ValueError: If strategy is "highest_score" and spans lack 'score' key.

    Examples:
        >>> spans = [
        ...     {"note_id": "1", "start": 0, "end": 10, "text": "long span"},
        ...     {"note_id": "1", "start": 0, "end": 5, "text": "short"},  # overlaps
        ...     {"note_id": "1", "start": 20, "end": 25, "text": "other"},  # no overlap
        ... ]
        >>> kept, removed = deduplicate_spans(spans)
        >>> len(kept), removed
        (2, 1)
    """
    if not spans:
        return [], 0

    # Validate score key for highest_score strategy
    if strategy == "highest_score":
        if "score" not in spans[0]:
            raise ValueError("Strategy 'highest_score' requires 'score' key in spans")

    # Group by note_id
    by_note: dict[str, list[dict]] = {}
    for span in spans:
        note_id = str(span.get("note_id", ""))
        if note_id not in by_note:
            by_note[note_id] = []
        by_note[note_id].append(span)

    kept_spans = []
    total_removed = 0

    for note_id, note_spans in by_note.items():
        # Sort based on strategy
        if strategy == "longest_wins":
            # Longest first, then earliest start, then earliest end
            sorted_spans = sorted(
                note_spans,
                key=lambda s: (-(int(s["end"]) - int(s["start"])), int(s["start"]), int(s["end"])),
            )
        else:  # highest_score
            # Highest score first, then longest, then earliest
            sorted_spans = sorted(
                note_spans,
                key=lambda s: (
                    -float(s.get("score", 0)),
                    -(int(s["end"]) - int(s["start"])),
                    int(s["start"]),
                ),
            )

        # Greedy selection
        kept_intervals: list[tuple[int, int]] = []
        for span in sorted_spans:
            start = int(span["start"])
            end = int(span["end"])

            # Skip invalid spans
            if end <= start:
                total_removed += 1
                continue

            # Check overlap with kept intervals
            overlaps = any(
                start < kept_end and kept_start < end
                for kept_start, kept_end in kept_intervals
            )

            if not overlaps:
                kept_spans.append(span)
                kept_intervals.append((start, end))
            else:
                total_removed += 1

    # Sort final result by (note_id, start, end)
    kept_spans.sort(
        key=lambda s: (str(s.get("note_id", "")), int(s["start"]), int(s["end"]))
    )

    return kept_spans, total_removed
