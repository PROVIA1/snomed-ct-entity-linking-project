import torch
import re
from .mention_detection import GlinerPrediction
from typing import List

def get_device() -> str:                                                                                                                                                                                                                                       
    if torch.cuda.is_available():                                                                                                                                                                                                                              
        return "cuda"                                                                                                                                                                                                                                          
    if torch.backends.mps.is_available():                                                                                                                                                                                                                      
        return "mps"
    return "cpu"

###################
#  GLINER UTILS  #
###################

def clean_mention_whitespace(mention: str) -> str:
    """Use regex + strip to clean up a mention from whitespace"""
    whitespace_pattern = re.compile(r"\s+")
    mention = mention.strip()
    mention = whitespace_pattern.sub(" ", mention)
    return mention

def align_offset_with_surface_form(text: str, start: int, end: int, trim_punctuation: bool = True) -> tuple:
    """
    - trims leading/trailing whitespace
    - (optionally) trims leading/trailing punctuation
    returns (start, end, raw_mention)
    """
    TRAIL_PUNCT = set(".,;:!?)]}>\"'")
    LEAD_PUNCT = set("([<{\"'")
    if start >= end:
        return start, end, ""

    # trim leading whitespace
    while start < end and text[start].isspace():
        start += 1

    # trim trailing whitespace
    while end > start and text[end - 1].isspace():
        end -= 1

    if trim_punctuation:
        while start < end and text[start] in LEAD_PUNCT:
            start += 1
            while start < end and text[start].isspace():
                start += 1

        # trim trailing punct
        while end > start and text[end - 1] in TRAIL_PUNCT:
            end -= 1
            while end > start and text[end - 1].isspace():
                end -= 1

    return start, end, text[start:end]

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

