from typing import Dict, List, Set, Tuple
import re
from dataclasses import dataclass


import ahocorasick
import torch
from gliner import GLiNER

from .config import Config, load_config
from .utils import (
    get_device,
    clean_mention_whitespace
)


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


