"""Entity Linking Pipeline orchestrator for the API.

Combines mention detection (GLiNER + Aho-Corasick) with entity linking
(KRISSBERT + Qdrant) in a single pipeline.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from ..blacklist import load_blacklist
from ..config import load_config
from ..entity_linking import EntityLinker
from ..mention_detection import AhoCorasickSpotter, Gliner
from ..merging import deduplicate_spans, merge_predictions
from ..preprocessing import SpanFilter, SpanFilterConfig
from ..types import LinkingCandidate

if TYPE_CHECKING:
    from .models import CandidateResponse, LinkedSpan


class EntityLinkingPipeline:
    """
    Orchestrates mention detection + entity linking.

    Loads all models eagerly on init:
    - GLiNER for neural NER
    - AhoCorasickSpotter for dictionary matching
    - EntityLinker (KrissbertEncoder + Qdrant)
    - SpanFilter for preprocessing

    Attributes:
        gliner: GLiNER model for neural NER
        spotter: AhoCorasickSpotter for dictionary matching (optional)
        linker: EntityLinker for SNOMED concept linking
        filter: SpanFilter for preprocessing spans
        gliner_labels: Labels to use for GLiNER prediction
        topk: Number of candidates per mention
    """

    def __init__(
        self,
        gliner_threshold: float = 0.5,
        gliner_labels: list[str] | None = None,
        surface_forms_path: str | Path | None = None,
        blacklist_path: str | Path | None = None,
        topk: int = 10,
    ):
        """
        Initialize the pipeline with all models.

        Args:
            gliner_threshold: Confidence threshold for GLiNER predictions
            gliner_labels: Labels for GLiNER (default: procedure, finding, body structure)
            surface_forms_path: Path to surface forms JSON for Aho-Corasick
            blacklist_path: Path to blacklist JSON for filtering
            topk: Number of SNOMED candidates per mention
        """
        config = load_config()

        # Default labels if not provided
        self.gliner_labels = gliner_labels or ["procedure", "finding", "body structure"]
        self.topk = topk

        print("Loading EntityLinkingPipeline...")

        # 1. Load GLiNER
        print("  Loading GLiNER...")
        self.gliner = Gliner(threshold=gliner_threshold)

        # 2. Load AhoCorasickSpotter (optional)
        if surface_forms_path:
            print(f"  Loading AhoCorasickSpotter from {surface_forms_path}...")
            self.spotter = self._load_spotter(surface_forms_path)
        else:
            print("  AhoCorasickSpotter not configured (skipping)")
            self.spotter = None

        # 3. Load EntityLinker (includes KrissbertEncoder + Qdrant)
        print("  Loading EntityLinker (KRISSBERT + Qdrant)...")
        self.linker = EntityLinker()

        # 4. Load SpanFilter with optional blacklist
        blacklist = set()
        if blacklist_path:
            try:
                blacklist = load_blacklist(blacklist_path)
                print(f"  Loaded blacklist with {len(blacklist)} terms")
            except FileNotFoundError:
                print(f"  Blacklist not found: {blacklist_path}")

        filter_config = SpanFilterConfig(blacklist=blacklist)
        self.filter = SpanFilter(filter_config)

        print("EntityLinkingPipeline ready!")

    def _load_spotter(self, surface_forms_path: str | Path) -> AhoCorasickSpotter:
        """Load AhoCorasickSpotter from surface forms JSON."""
        path = Path(surface_forms_path)
        if not path.exists():
            raise FileNotFoundError(f"Surface forms file not found: {path}")

        with open(path, "r", encoding="utf-8") as f:
            forms = set(json.load(f))

        spotter = AhoCorasickSpotter(require_boundaries=True)
        spotter.add_forms(forms)
        spotter.build()

        return spotter

    def link(self, note_id: str, text: str) -> list[dict]:
        """
        Full pipeline: detect → filter → merge → link.

        Args:
            note_id: Unique identifier for the note
            text: Clinical note text

        Returns:
            List of LinkedSpan dicts with candidates
        """
        # 1. GLiNER detection
        gliner_preds = self.gliner.predict(text, labels=self.gliner_labels)

        # Convert to dict format
        gliner_dicts = [
            {
                "note_id": note_id,
                "start": p.start,
                "end": p.end,
                "text": p.text,
                "score": p.score,
                "label": p.label,
            }
            for p in gliner_preds
        ]

        # 2. Aho-Corasick detection (if loaded)
        aho_dicts = []
        if self.spotter:
            aho_dicts = self.spotter.spot(text, note_id)
            # Add default score for merging
            for d in aho_dicts:
                d["score"] = 1.0

        # 3. Merge predictions
        if aho_dicts:
            merged = merge_predictions([gliner_dicts, aho_dicts], ["gliner", "aho"])
        else:
            merged = merge_predictions([gliner_dicts], ["gliner"])

        # 4. Deduplicate spans
        deduped, _ = deduplicate_spans(merged)

        # 5. Filter noisy spans
        notes_map = {note_id: text}
        kept, _ = self.filter.filter(deduped, notes_map)

        if not kept:
            return []

        # 6. Entity linking
        mentions_df = pd.DataFrame(kept)
        notes_df = pd.DataFrame([{"note_id": note_id, "text": text}])

        linked = self.linker.link(
            mentions_df,
            notes_df,
            topk=self.topk,
            show_progress=False,
        )

        # 7. Convert to response format
        results = []
        for mention in linked:
            candidates = [
                {
                    "concept_id": c.concept_id,
                    "score": c.score,
                    "matched_term": c.matched_term,
                    "fsn": f"{c.matched_term} ({c.semantic_tag})" if c.semantic_tag else c.matched_term,
                    "semantic_tag": c.semantic_tag,
                    "source": c.source,
                }
                for c in mention.candidates
            ]

            # Find original source and entity_type from kept spans
            source = ""
            entity_type = None
            for span in kept:
                if span["start"] == mention.start and span["end"] == mention.end:
                    source = span.get("source", "")
                    entity_type = span.get("label")  # GLiNER label is the entity type
                    break

            results.append({
                "start": mention.start,
                "end": mention.end,
                "mention": mention.mention,
                "entity_type": entity_type,
                "candidates": candidates,
                "source": source,
            })

        return results

    def link_text(self, text: str, topk: int | None = None) -> list[dict]:
        """
        Link a single term/phrase without context.

        Args:
            text: Term or phrase to link
            topk: Number of candidates (defaults to self.topk)

        Returns:
            List of candidate dicts
        """
        topk = topk or self.topk
        candidates = self.linker.link_text(text, topk=topk)

        return [
            {
                "concept_id": c.concept_id,
                "score": c.score,
                "matched_term": c.matched_term,
                "fsn": f"{c.matched_term} ({c.semantic_tag})" if c.semantic_tag else c.matched_term,
                "semantic_tag": c.semantic_tag,
                "source": c.source,
            }
            for c in candidates
        ]
