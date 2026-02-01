"""
Data types for mention detection.
"""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class DetectedMention:
    """A detected medical mention span."""

    start: int
    end: int
    text: str
    score: float | None = None
    source: str | None = None  # "gliner" or "ahocorasick"


@dataclass(frozen=True, slots=True)
class CleanupResult:
    """Result of span cleanup processing."""

    kept: list[DetectedMention]
    dropped: list[tuple[DetectedMention, str]]  # (mention, drop_reason)
