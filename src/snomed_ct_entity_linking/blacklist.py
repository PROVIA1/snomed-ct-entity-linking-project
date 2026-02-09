"""Blacklist generation and management for low-precision terms.

This module provides tools for:
- Computing per-term precision against gold annotations
- Generating blacklists of terms that frequently produce false positives
- Loading/saving blacklists to JSON files
- Filtering predictions using blacklists

The blacklist workflow:
1. Run predictions on training data
2. Compute term precision against gold annotations
3. Generate blacklist of terms below precision threshold
4. Apply blacklist to filter future predictions
"""

from pathlib import Path
import json


def compute_span_iou(
    start1: int,
    end1: int,
    start2: int,
    end2: int,
) -> float:
    """Compute Intersection over Union for two spans.

    IoU measures overlap as intersection / union, commonly used for
    evaluating span prediction quality.

    Args:
        start1: Start offset of first span.
        end1: End offset of first span (exclusive).
        start2: Start offset of second span.
        end2: End offset of second span (exclusive).

    Returns:
        IoU score between 0.0 (no overlap) and 1.0 (identical spans).

    Examples:
        >>> compute_span_iou(0, 10, 0, 10)  # Identical
        1.0
        >>> compute_span_iou(0, 10, 5, 15)  # Partial overlap
        0.3333333333333333
        >>> compute_span_iou(0, 5, 10, 15)  # No overlap
        0.0
    """
    intersection = max(0, min(end1, end2) - max(start1, start2))
    union = max(end1, end2) - min(start1, start2)

    if union <= 0:
        return 0.0

    return intersection / union


def compute_term_precision(
    predictions: list[dict],
    gold_annotations: list[dict],
    iou_threshold: float = 0.5,
    text_key: str | None = None,
) -> dict[str, dict]:
    """Compute precision statistics per term.

    For each unique term in predictions, counts how many predictions
    match a gold annotation (true positives) vs. don't (false positives).

    Args:
        predictions: List of prediction dicts with note_id, start, end,
            and text (or mention) keys.
        gold_annotations: List of gold annotation dicts with note_id,
            start, end keys.
        iou_threshold: Minimum IoU to consider a match (default: 0.5).
        text_key: Key for the term text in predictions. If None, auto-detects
            'text' or 'mention'.

    Returns:
        Dict mapping term to stats dict:
        {"term": {"tp": int, "fp": int, "total": int, "precision": float}}

    Raises:
        ValueError: If predictions lack both 'text' and 'mention' keys.
    """
    # Auto-detect text key
    if text_key is None:
        if predictions and "text" in predictions[0]:
            text_key = "text"
        elif predictions and "mention" in predictions[0]:
            text_key = "mention"
        elif not predictions:
            return {}
        else:
            raise ValueError(
                "Predictions must have 'text' or 'mention' key, "
                f"found keys: {list(predictions[0].keys())}"
            )

    # Build gold lookup: note_id -> list of (start, end)
    gold_by_note: dict[str, list[tuple[int, int]]] = {}
    for gold in gold_annotations:
        note_id = str(gold["note_id"])
        if note_id not in gold_by_note:
            gold_by_note[note_id] = []
        gold_by_note[note_id].append((int(gold["start"]), int(gold["end"])))

    # Count TP/FP per term
    term_stats: dict[str, dict[str, int]] = {}

    for pred in predictions:
        # Normalize term
        term = pred.get(text_key, "")
        if isinstance(term, str):
            term = term.lower().strip()
        else:
            continue

        if not term:
            continue

        # Initialize term stats
        if term not in term_stats:
            term_stats[term] = {"tp": 0, "fp": 0}

        # Check if matches any gold in same note
        note_id = str(pred["note_id"])
        pred_start = int(pred["start"])
        pred_end = int(pred["end"])
        golds = gold_by_note.get(note_id, [])

        is_tp = any(
            compute_span_iou(pred_start, pred_end, g_start, g_end) >= iou_threshold
            for g_start, g_end in golds
        )

        if is_tp:
            term_stats[term]["tp"] += 1
        else:
            term_stats[term]["fp"] += 1

    # Calculate precision
    result = {}
    for term, stats in term_stats.items():
        tp = stats["tp"]
        fp = stats["fp"]
        total = tp + fp
        precision = tp / total if total > 0 else 0.0
        result[term] = {
            "tp": tp,
            "fp": fp,
            "total": total,
            "precision": precision,
        }

    return result


def generate_blacklist(
    predictions: list[dict],
    gold_annotations: list[dict],
    precision_threshold: float = 0.5,
    min_occurrences: int = 5,
    iou_threshold: float = 0.5,
    text_key: str | None = None,
) -> set[str]:
    """Generate blacklist of low-precision terms.

    Terms are blacklisted if:
    1. They appear at least min_occurrences times
    2. Their precision is below precision_threshold

    This filters out terms that frequently produce false positives
    while allowing infrequent terms (which may just need more data).

    Args:
        predictions: List of prediction dicts with note_id, start, end,
            and text (or mention) keys.
        gold_annotations: List of gold annotation dicts with note_id,
            start, end keys.
        precision_threshold: Minimum precision to avoid blacklist (default: 0.5).
        min_occurrences: Minimum term occurrences to consider (default: 5).
        iou_threshold: Minimum IoU to consider a match (default: 0.5).
        text_key: Key for term text in predictions. Auto-detects if None.

    Returns:
        Set of blacklisted terms (lowercase, stripped).

    Examples:
        >>> preds = [
        ...     {"note_id": "1", "start": 0, "end": 5, "text": "noisy"},
        ...     {"note_id": "1", "start": 0, "end": 5, "text": "noisy"},
        ...     {"note_id": "1", "start": 0, "end": 5, "text": "noisy"},
        ...     {"note_id": "1", "start": 0, "end": 5, "text": "noisy"},
        ...     {"note_id": "1", "start": 0, "end": 5, "text": "noisy"},
        ... ]
        >>> gold = []  # No gold matches
        >>> blacklist = generate_blacklist(preds, gold, min_occurrences=5)
        >>> "noisy" in blacklist
        True
    """
    term_stats = compute_term_precision(
        predictions, gold_annotations, iou_threshold, text_key
    )

    blacklist = set()
    for term, stats in term_stats.items():
        if stats["total"] >= min_occurrences and stats["precision"] < precision_threshold:
            blacklist.add(term)

    return blacklist


def filter_by_blacklist(
    predictions: list[dict],
    blacklist: set[str],
    text_key: str | None = None,
) -> tuple[list[dict], int]:
    """Filter predictions using a blacklist.

    Removes predictions whose normalized term appears in the blacklist.

    Args:
        predictions: List of prediction dicts.
        blacklist: Set of blacklisted terms (lowercase).
        text_key: Key for term text. Auto-detects 'text' or 'mention' if None.

    Returns:
        Tuple of (kept predictions, count of removed predictions).

    Examples:
        >>> preds = [
        ...     {"note_id": "1", "start": 0, "end": 5, "text": "good"},
        ...     {"note_id": "1", "start": 10, "end": 15, "text": "bad"},
        ... ]
        >>> blacklist = {"bad"}
        >>> kept, removed = filter_by_blacklist(preds, blacklist)
        >>> len(kept), removed
        (1, 1)
    """
    if not predictions:
        return [], 0

    # Auto-detect text key
    if text_key is None:
        if "text" in predictions[0]:
            text_key = "text"
        elif "mention" in predictions[0]:
            text_key = "mention"
        else:
            # No text key found, return all
            return predictions.copy(), 0

    kept = []
    removed = 0

    for pred in predictions:
        term = pred.get(text_key, "")
        if isinstance(term, str):
            normalized = term.lower().strip()
        else:
            normalized = ""

        if normalized in blacklist:
            removed += 1
        else:
            kept.append(pred)

    return kept, removed


def load_blacklist(path: str | Path) -> set[str]:
    """Load blacklist terms from JSON file.

    Supports two formats:
    - List: ["term1", "term2", ...]
    - Dict with 'blacklist' key: {"blacklist": ["term1", ...]}

    Args:
        path: Path to blacklist JSON file.

    Returns:
        Set of lowercase blacklist terms.

    Raises:
        FileNotFoundError: If file doesn't exist.
        ValueError: If JSON format is invalid.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Blacklist file not found: {path}")

    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, list):
        return set(term.lower().strip() for term in data)
    elif isinstance(data, dict) and "blacklist" in data:
        return set(term.lower().strip() for term in data["blacklist"])
    else:
        raise ValueError(
            "Invalid blacklist format: expected list or dict with 'blacklist' key"
        )


def save_blacklist(blacklist: set[str], path: str | Path) -> None:
    """Save blacklist to JSON file.

    Saves as a sorted list for consistent output and easy inspection.

    Args:
        blacklist: Set of terms to save.
        path: Output path for JSON file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as file:
        json.dump(sorted(blacklist), file, indent=2)
