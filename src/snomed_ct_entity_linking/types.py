from dataclasses import dataclass


@dataclass
class GlinerPrediction:
    start: int
    end: int
    text: str
    label: str
    score: float
