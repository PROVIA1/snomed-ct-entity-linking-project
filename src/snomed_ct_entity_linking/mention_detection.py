from typing import Dict, List, Set, Tuple
import re
from dataclasses import dataclass


import ahocorasick
import torch
from gliner import GliNer

from .config import Config, load_config
from .utils import get_device


###############
#   GLINER    #
###############

@dataclass
class GlinerPrediction:
    start: int
    end: int
    text: str
    label: str
    score: float

class Gliner:

    def __init__(
            self,
            model_path: str,
            threshold: float = 0.5
    ):

        self.model_path = load_config().models.gliner
        self.device = get_device()
        self.model = self._load_model(model_path)
        self.threshold = threshold
   
    def _load_model(self, model_path: str) -> GliNer:
        gliner = GliNer.from_pretrained(model_path)
        gliner.to(self.device)
        return gliner
    
    def predict(self, text: str, labels: List[str]) -> List[GlinerPrediction]:
        """Extract mentions from text."""
        if not isinstance(text, str) or not text.strip():
            return []

        all_predictions = []

        for chunk_start, _, chunk_text in self.chunk_text(text):
            raw_predictions = self.model.predict_entities(
                chunk_text, labels=labels, threshold=self.threshold
            )
            for raw in raw_predictions:
                start = int(raw["start"]) + chunk_start
                end = int(raw["end"]) + chunk_start
                start, end, _ = self.align_offset_with_surface_form(text, start, end)
                if start < end:
                    all_predictions.append(GlinerPrediction(
                        start=start,
                        end=end,
                        text=self.clean_mention_whitespace(text[start:end]),
                        label=raw["label"],
                        score=raw.get("score", 0.0),
                    ))

        return self.prune_overlapping_spans(all_predictions)

    @staticmethod
    def clean_mention_whitespace(mention: str) -> str:
        """Use regex + strip to clean up a mention from whitespace"""
        whitespace_pattern = re.compile(r"\s+")
        mention = mention.strip()
        mention = whitespace_pattern.sub(" ", mention)
        return mention
    
    @staticmethod
    def align_offset_with_surface_form(text: str, start: int, end: int, trimp_punctuation: bool = True) -> tuple:
        """
        - trims leading/trailing whitespace
        - (optionally) trims leading/trailing punctuation
        returns (start, end, raw_mention)
        """
        TRAIL_PUNCT = set(".,;:!?)]}>\"'")
        LEAD_PUNCT = set("([<{\"'")
        if start > end:
            return start, end, ""
        
        # trim leading whitespace
        while start < end and text[start] and text[end - 1].isspace():
            start += 1

        # trim trailing whitespace
        while end > start and text[end - 1].isspace():
            end -= 1
        
        if trimp_punctuation:
            while start < end and text[start] in LEAD_PUNCT:
                start += 1
                while start < end and text[start].isspace():
                    start += 1
        
        # trim trailing punct (common source of +2/+3 end drift)
            while end > start and text[end - 1] in TRAIL_PUNCT:
                end -= 1
                while end > start and text[end - 1].isspace():
                    end -= 1
        
        return start, end, text[start:end]

    @staticmethod
    def prune_overlapping_spans(predictions: List[GlinerPrediction]) -> List[GlinerPrediction]:
        """
        Greedy non-overlap pruning: longest span wins.
        Ties broken by earlier start position.
        """
        # Sort by length (longest first), then start position
        predictions = sorted(predictions, key=lambda prediction: (-(prediction.end - prediction.start), prediction.start))

        chosen = []
        kept_intervals = []
        for prediction in predictions:
            if prediction.end <= prediction.start:
                continue

            # Check overlap with already kept intervals
            overlaps = any(prediction.start < ke and ks < prediction.end for ks, ke in kept_intervals)
            if not overlaps:
                chosen.append(prediction)
                kept_intervals.append((prediction.start, prediction.end))

        chosen.sort(key=lambda prediction: (prediction.start, prediction.end))
        return chosen
    
    @staticmethod
    def chunk_text(text: str, max_chars: int = 8000, overlap: int = 800) -> List[tuple]:
        """
        Returns list of (chunk_start, chunk_end, chunk_text).
        Choose max_chars so GLiNER doesn't truncate internally.
        """
        text_length = len(text)
        chunks = []
        step = max_chars - overlap
        start = 0
        while start < text_length:
            end = min(start + max_chars, text_length)
            chunks.append((start, end, text[start:end]))
            if end == text_length:
                break
            start += step
        return chunks

    def predict(self, text: str, labels: List[str]) -> List[GlinerPrediction]:
        """Extract mentions from text."""
        if not isinstance(text, str) or not text.strip():
            return []

        all_predictions = []

        for chunk_start, _, chunk_text in self.chunk_text(text):
            raw_predictions = self.model.predict_entities(
                chunk_text, labels=labels, threshold=self.threshold
            )
            for raw in raw_predictions:
                start = int(raw["start"]) + chunk_start
                end = int(raw["end"]) + chunk_start
                start, end, _ = self.align_offset_with_surface_form(text, start, end)
                if start < end:
                    all_predictions.append(GlinerPrediction(
                        start=start,
                        end=end,
                        text=self.clean_mention_whitespace(text[start:end]),
                        label=raw["label"],
                        score=raw.get("score", 0.0),
                    ))

        return self.prune_overlapping_spans(all_predictions)
