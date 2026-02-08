"""
Aho-Corasick dictionary-based mention spotting.

Fast dictionary lookup using an Aho-Corasick automaton built from
surface forms extracted from training data.
"""

import json
from pathlib import Path

from snomed_ct_entity_linking.mention_detection.types import DetectedMention

# Word boundary characters (from research stage_1/ahocorasick_spotter.py)
DEFAULT_BOUNDARY: set[str] = set(' \t\n\r.,;:!?()[]{}"\'-/\\<>|@#$%^&*+=~`')


class DictionarySpotter:
    """
    Aho-Corasick based dictionary spotter.

    Args:
        surface_forms: Set of surface forms to spot, or path to file
        min_length: Minimum mention length
        case_sensitive: Whether matching is case-sensitive
    """

    def __init__(
        self,
        surface_forms: set[str] | Path | None = None,
        min_length: int = 2,
        case_sensitive: bool = False,
    ) -> None:
        self.min_length = min_length
        self.case_sensitive = case_sensitive

        self._automaton = None
        self._surface_forms: set[str] = set()

        if surface_forms is not None:
            if isinstance(surface_forms, Path):
                self.load_surface_forms(surface_forms)
            else:
                self._surface_forms = surface_forms

    def load_surface_forms(self, path: Path) -> None:
        """
        Load surface forms from a file.

        Supports:
        - JSON file: list of strings or set serialization
        - Text file: one surface form per line
        """
        path = Path(path)

        if path.suffix.lower() == ".json":
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    self._surface_forms = set(data)
                elif isinstance(data, dict) and "surface_forms" in data:
                    self._surface_forms = set(data["surface_forms"])
                else:
                    raise ValueError(f"Unexpected JSON structure in {path}")
        else:
            # Assume one term per line
            with open(path, encoding="utf-8") as f:
                self._surface_forms = {line.strip() for line in f if line.strip()}

        # Filter by minimum length
        self._surface_forms = {sf for sf in self._surface_forms if len(sf) >= self.min_length}

    def build_automaton(self) -> None:
        """Build the Aho-Corasick automaton from surface forms."""
        try:
            import ahocorasick
        except ImportError as e:
            raise ImportError(
                "ahocorasick is required. Install with: pip install pyahocorasick"
            ) from e

        self._automaton = ahocorasick.Automaton()

        for sf in self._surface_forms:
            # Store the original surface form as value
            key = sf if self.case_sensitive else sf.lower()
            # Use the original form as the value for output
            self._automaton.add_word(key, sf)

        self._automaton.make_automaton()

    @property
    def is_ready(self) -> bool:
        """Check if automaton is built and ready."""
        return self._automaton is not None

    def spot(self, text: str) -> list[DetectedMention]:
        """
        Spot all dictionary matches in text.

        Args:
            text: Text to search

        Returns:
            List of spotted mentions with character offsets
        """
        if not self.is_ready:
            raise RuntimeError("Automaton not built. Call build_automaton() first.")

        if not text or not text.strip():
            return []

        # Normalize whitespace and track positions
        normalized, pos_map = self._normalize_text(text)

        # Search in normalized text
        search_text = normalized if self.case_sensitive else normalized.lower()

        mentions: list[DetectedMention] = []

        for end_idx, original_sf in self._automaton.iter(search_text):
            # end_idx is the position of the last character of the match
            match_len = len(original_sf)
            start_idx = end_idx - match_len + 1

            # Map back to original positions
            if start_idx < 0 or start_idx >= len(pos_map):
                continue

            orig_start = pos_map[start_idx]
            # For end, we need the position after the last char
            orig_end = pos_map[end_idx] + 1 if end_idx < len(pos_map) else len(text)

            # Check word boundaries in original text
            if not self._is_word_boundary(text, orig_start, orig_end):
                continue

            # Get the actual text from original
            mention_text = text[orig_start:orig_end]

            # Skip if too short after boundary adjustments
            if len(mention_text.strip()) < self.min_length:
                continue

            mentions.append(
                DetectedMention(
                    start=orig_start,
                    end=orig_end,
                    text=mention_text,
                    score=1.0,  # Dictionary matches have confidence 1.0
                    source="ahocorasick",
                )
            )

        # Remove overlapping spans, keeping longest (matching research implementation)
        if not mentions:
            return []

        # Sort by length descending, then by start position
        mentions.sort(key=lambda m: (-(m.end - m.start), m.start))

        kept: list[DetectedMention] = []
        for m in mentions:
            # Check if this mention overlaps with any already kept
            overlaps = any(
                not (m.end <= k.start or k.end <= m.start)
                for k in kept
            )
            if not overlaps:
                kept.append(m)

        return sorted(kept, key=lambda m: (m.start, m.end))

    def _normalize_text(self, text: str) -> tuple[str, list[int]]:
        """
        Normalize whitespace and track position mapping.

        Collapses multiple whitespace to single space to match
        how surface forms are typically stored.

        Returns:
            (normalized_text, original_position_mapping)
            pos_map[i] gives the original text position for normalized position i
        """
        normalized_chars: list[str] = []
        pos_map: list[int] = []

        prev_was_space = False

        for i, char in enumerate(text):
            if char.isspace():
                if not prev_was_space:
                    normalized_chars.append(" ")
                    pos_map.append(i)
                    prev_was_space = True
                # Skip additional whitespace
            else:
                normalized_chars.append(char)
                pos_map.append(i)
                prev_was_space = False

        return "".join(normalized_chars), pos_map

    def _is_word_boundary(self, text: str, start: int, end: int) -> bool:
        """
        Check if span boundaries align with word boundaries.

        Uses explicit boundary character set (matching research implementation).
        """
        # Check start boundary
        if start > 0:
            prev_char = text[start - 1]
            if prev_char not in DEFAULT_BOUNDARY:
                return False

        # Check end boundary
        if end < len(text):
            next_char = text[end]
            if next_char not in DEFAULT_BOUNDARY:
                return False

        return True

    def add_surface_forms(self, forms: set[str]) -> None:
        """
        Add additional surface forms.

        Note: Requires rebuilding the automaton.
        """
        self._surface_forms.update(sf for sf in forms if len(sf) >= self.min_length)
        # Invalidate automaton
        self._automaton = None

    def remove_surface_forms(self, forms: set[str]) -> None:
        """
        Remove surface forms.

        Note: Requires rebuilding the automaton.
        """
        self._surface_forms -= forms
        # Invalidate automaton
        self._automaton = None

    @property
    def num_surface_forms(self) -> int:
        """Return number of loaded surface forms."""
        return len(self._surface_forms)
