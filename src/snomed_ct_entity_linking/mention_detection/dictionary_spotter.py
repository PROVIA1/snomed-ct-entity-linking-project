"""
Aho-Corasick dictionary-based mention spotting.

Fast dictionary lookup using an Aho-Corasick automaton built from
surface forms extracted from training data.
"""

from pathlib import Path

from snomed_ct_entity_linking.mention_detection.types import DetectedMention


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
        """Load surface forms from a file (one per line or JSON)."""
        raise NotImplementedError("TODO: Implement surface form loading")

    def build_automaton(self) -> None:
        """Build the Aho-Corasick automaton from surface forms."""
        raise NotImplementedError("TODO: Implement automaton building")

    def spot(self, text: str) -> list[DetectedMention]:
        """
        Spot all dictionary matches in text.

        Args:
            text: Text to search

        Returns:
            List of spotted mentions with character offsets
        """
        raise NotImplementedError("TODO: Implement dictionary spotting")

    def _normalize_text(self, text: str) -> tuple[str, list[int]]:
        """
        Normalize whitespace and track position mapping.

        Returns:
            (normalized_text, original_position_mapping)
        """
        raise NotImplementedError("TODO: Implement text normalization")

    def _is_word_boundary(self, text: str, start: int, end: int) -> bool:
        """Check if span boundaries align with word boundaries."""
        raise NotImplementedError("TODO: Implement word boundary checking")
