"""SNOMED-CT Entity Linking Library."""

__version__ = "0.1.0"

# Preprocessing
from .preprocessing import SpanFilter, SpanFilterConfig

# Merging
from .merging import merge_predictions, deduplicate_spans, normalize_prediction_schema

# Blacklist
from .blacklist import (
    generate_blacklist,
    compute_term_precision,
    compute_span_iou,
    filter_by_blacklist,
    load_blacklist,
    save_blacklist,
)

__all__ = [
    # Preprocessing
    "SpanFilter",
    "SpanFilterConfig",
    # Merging
    "merge_predictions",
    "deduplicate_spans",
    "normalize_prediction_schema",
    # Blacklist
    "generate_blacklist",
    "compute_term_precision",
    "compute_span_iou",
    "filter_by_blacklist",
    "load_blacklist",
    "save_blacklist",
]
