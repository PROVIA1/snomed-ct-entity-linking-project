from typing import List, Set, Dict

import ahocorasick
import torch
from gliner import GLiNER

from .config import load_config
from .types import GlinerPrediction
from .utils import (
    get_device,
    clean_mention_whitespace,
    align_offset_with_surface_form,
    prune_overlapping_spans,
    chunk_text,
    build_normalization_map,
)

class Gliner:

    def __init__(
            self,
            model_path: str | None = None,
            threshold: float = 0.5
    ):
        self.model_path = model_path or load_config().models.gliner
        self.device = get_device()
        self.model = self._load_model(self.model_path)
        self.threshold = threshold
   
    def _load_model(self, model_path: str) -> GLiNER:
        gliner = GLiNER.from_pretrained(model_path)
        gliner.to(self.device)
        return gliner
    
    def predict(self, text: str, labels: List[str]) -> List[GlinerPrediction]:
        """Extract mentions from text."""
        self.model.eval()

        if not isinstance(text, str) or not text.strip():
            return []

        all_predictions = []

        for chunk_start, _, chunk in chunk_text(text):
            raw_predictions = self.model.predict_entities(
                chunk, labels=labels, threshold=self.threshold
            )
            for raw in raw_predictions:
                start = int(raw["start"]) + chunk_start
                end = int(raw["end"]) + chunk_start
                start, end, _ = align_offset_with_surface_form(text, start, end)
                if start < end:
                    all_predictions.append(GlinerPrediction(
                        start=start,
                        end=end,
                        text=text[start:end],  # Raw text, normalize after pruning
                        label=raw["label"],
                        score=raw.get("score", 0.0),
                    ))

        # Prune overlapping spans first, then normalize text
        pruned = prune_overlapping_spans(all_predictions)
        return [
            GlinerPrediction(
                start=p.start,
                end=p.end,
                text=clean_mention_whitespace(p.text),
                label=p.label,
                score=p.score,
            )
            for p in pruned
        ]


class AhoCorasickSpotter:
    """
    Aho-Corasick automaton for dictionary-based span detection.

    Patterns are stored normalized (whitespace collapsed, lowercase).
    Search text is normalized before matching, with position mapping
    to recover original character positions.

    This is useful for high-recall mention detection using surface forms
    extracted from training annotations.
    """

    DEFAULT_BOUNDARY_CHARS = set(' \t\n\r.,;:!?()[]{}"\'-/\\<>|@#$%^&*+=~`')

    def __init__(
        self,
        require_boundaries: bool = True,
        boundary_chars: Set[str] = None,
    ):
        """
        Initialize the spotter.

        Args:
            require_boundaries: If True, only match at word boundaries
            boundary_chars: Set of characters that count as word boundaries
                           (default: punctuation and whitespace)
        """
        self.automaton = ahocorasick.Automaton()
        self.forms: Set[str] = set()
        self.require_boundaries = require_boundaries
        self.boundary_chars = boundary_chars or self.DEFAULT_BOUNDARY_CHARS
        self._built = False

    def add_forms(self, forms: Set[str]) -> None:
        """
        Add normalized surface forms to the automaton.

        Args:
            forms: Set of normalized (lowercase, whitespace-collapsed) surface forms
        """
        self.forms = forms
        for form in forms:
            self.automaton.add_word(form, form)

    def build(self) -> None:
        """Build the automaton. Must be called after add_forms() and before spot()."""
        self.automaton.make_automaton()
        self._built = True

    def _is_boundary(self, text: str, pos: int, before: bool) -> bool:
        """Check if position is at a word boundary in the original text."""
        if before:
            return pos == 0 or text[pos - 1] in self.boundary_chars
        return pos >= len(text) or text[pos] in self.boundary_chars

    def spot(self, text: str, note_id: str = "") -> List[Dict]:
        """
        Find all surface form spans in text.

        Args:
            text: Text to search in
            note_id: Optional note ID to include in results

        Returns:
            List of dicts with keys: note_id, start, end, text
            Positions are in original (non-normalized) character indices.
        """
        if not self._built:
            raise RuntimeError("Automaton not built. Call build() first.")

        # Normalize text and build position mapping
        normalized_text, position_map = build_normalization_map(text)
        normalized_lower = normalized_text.lower()

        matches = []

        for end_idx, form in self.automaton.iter(normalized_lower):
            norm_start = end_idx - len(form) + 1

            if norm_start >= len(position_map):
                continue

            orig_start = position_map[norm_start]

            # Walk original text to find end position
            orig_end = orig_start
            j = 0

            while j < len(form) and orig_end < len(text):
                fch = form[j]
                och = text[orig_end]

                if fch == ' ':
                    # Form has space - consume whitespace in original
                    if och not in ' \t\n\r':
                        break
                    while orig_end < len(text) and text[orig_end] in ' \t\n\r':
                        orig_end += 1
                    j += 1
                    continue

                if och in ' \t\n\r':
                    break
                if och.lower() != fch:
                    break

                orig_end += 1
                j += 1

            if j != len(form):
                continue

            # Check word boundaries
            if self.require_boundaries:
                if not self._is_boundary(text, orig_start, before=True):
                    continue
                if not self._is_boundary(text, orig_end, before=False):
                    continue

            matches.append({
                "note_id": note_id,
                "start": orig_start,
                "end": orig_end,
                "text": text[orig_start:orig_end],
            })

        # Deduplicate: keep longest spans when overlapping
        if matches:
            matches.sort(key=lambda m: (-(m["end"] - m["start"]), m["start"]))
            kept = []
            for m in matches:
                overlaps = any(
                    not (m["end"] <= k["start"] or k["end"] <= m["start"])
                    for k in kept
                )
                if not overlaps:
                    kept.append(m)
            matches = sorted(kept, key=lambda m: m["start"])

        return matches

    @classmethod
    def from_annotations(
        cls,
        notes: List[Dict],
        annotations: List[Dict],
        min_length: int = 2,
        require_boundaries: bool = True,
    ) -> "AhoCorasickSpotter":
        """
        Build a spotter from training annotations.

        Convenience method that extracts surface forms and builds the automaton.

        Args:
            notes: List of note dicts with 'note_id' and 'text' keys
            annotations: List of annotation dicts with 'note_id', 'start', 'end' keys
            min_length: Minimum surface form length to include
            require_boundaries: Whether to require word boundaries for matches

        Returns:
            Built AhoCorasickSpotter ready for spot() calls
        """
        from .data import extract_surface_forms

        surface_forms = extract_surface_forms(notes, annotations, min_length)

        spotter = cls(require_boundaries=require_boundaries)
        spotter.add_forms(surface_forms)
        spotter.build()

        return spotter

