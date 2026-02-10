# snomed_ct_entity_linking

A Python library for linking clinical text mentions to SNOMED CT concepts.

## Overview

This library provides a complete pipeline for clinical entity linking:

1. **Mention Detection**: Identify medical entities in text using GLiNER (neural NER) and Aho-Corasick (dictionary matching)
2. **Span Filtering**: Remove noise (stopwords, lab values, section headers)
3. **Entity Linking**: Map mentions to SNOMED CT concepts using KRISSBERT embeddings and Qdrant vector search

## Installation

```bash
# From project root
uv sync

# Or with pip
pip install -e .
```

## Quick Start

### As a Library

```python
from snomed_ct_entity_linking import EntityLinker

# Initialize (loads KRISSBERT + connects to Qdrant)
linker = EntityLinker()

# Link a single term
candidates = linker.link_text("myocardial infarction", topk=5)
for c in candidates:
    print(f"{c.concept_id}: {c.matched_term} ({c.score:.3f})")

# Link mentions in a clinical note
import pandas as pd

mentions = pd.DataFrame({
    "note_id": ["1", "1"],
    "start": [22, 45],
    "end": [32, 64],
})
notes = pd.DataFrame({
    "note_id": ["1"],
    "text": ["Patient presents with chest pain and shortness of breath."],
})

results = linker.link(mentions, notes, topk=10)
for r in results:
    print(f"{r.mention}: {r.candidates[0].concept_id if r.candidates else 'No match'}")
```

### As a REST API

```bash
# Start the server
uv run serve

# Query the API
curl -X POST http://localhost:8000/link-text \
  -H "Content-Type: application/json" \
  -d '{"text": "myocardial infarction"}'
```

### CLI Commands

```bash
# Extract SNOMED terms from RF2 files
uv run extract-terms

# Build vector index in Qdrant
uv run build-index

# Extract surface forms for Aho-Corasick
uv run extract-surface-forms

# Generate blacklist from predictions
uv run generate-blacklist --predictions preds.csv
```

---

## Module Reference

### Core Components

#### `EntityLinker`

High-level class for linking mentions to SNOMED concepts.

```python
from snomed_ct_entity_linking import EntityLinker

linker = EntityLinker(
    encoder=None,           # KrissbertEncoder (auto-created if None)
    qdrant_client=None,     # Qdrant client (auto-connected if None)
    collection_name=None,   # Falls back to config
    context_window=20,      # Words of context on each side
)

# Link mentions with context
results = linker.link(mentions_df, notes_df, topk=10)

# Link single term (no context)
candidates = linker.link_text("chest pain", topk=5)

# Link with type filtering
candidates = linker.link_text_filtered("appendectomy", "procedure", topk=5)
```

#### `KrissbertEncoder`

Encodes mentions with entity markers for vector similarity.

```python
from snomed_ct_entity_linking import KrissbertEncoder

encoder = KrissbertEncoder(
    model_path=None,    # Falls back to config
    device="auto",      # cuda/mps/cpu
    max_len=128,
)

# Encode with context: (left, mention, right) triples
triples = [("patient has", "chest pain", "and fever")]
vectors = encoder.encode(triples, batch_size=256)

# Encode terms without context
vectors = encoder.encode_terms(["myocardial infarction", "chest pain"])

# Get embedding dimension
print(encoder.hidden_size)  # 768
```

### Mention Detection

#### `Gliner`

Neural NER using GLiNER model.

```python
from snomed_ct_entity_linking import Gliner

gliner = Gliner(
    model_path=None,     # Falls back to config
    threshold=0.5,       # Confidence threshold
)

predictions = gliner.predict(
    text="Patient has chest pain and fever.",
    labels=["procedure", "finding", "body structure"],
)

for p in predictions:
    print(f"{p.start}-{p.end}: {p.text} ({p.label}, {p.score:.2f})")
```

#### `AhoCorasickSpotter`

Dictionary-based mention detection using Aho-Corasick automaton.

```python
from snomed_ct_entity_linking import AhoCorasickSpotter

# Build from surface forms
spotter = AhoCorasickSpotter(require_boundaries=True)
spotter.add_forms({"chest pain", "myocardial infarction", "fever"})
spotter.build()

# Find mentions
matches = spotter.spot("Patient has chest pain.", note_id="note-001")
# [{"note_id": "note-001", "start": 12, "end": 22, "text": "chest pain"}]

# Or build from training annotations
spotter = AhoCorasickSpotter.from_annotations(notes, annotations, min_length=2)
```

### Preprocessing

#### `SpanFilter`

Filters noisy span predictions.

```python
from snomed_ct_entity_linking import SpanFilter, SpanFilterConfig

config = SpanFilterConfig(
    filter_stopwords=True,
    filter_anonymous=True,      # "___ " patterns
    filter_punctuation=True,
    filter_digits_only=True,
    filter_lab_values=True,     # "Na-139" patterns
    filter_headers=True,        # Section headers
    filter_excluded_sections=True,
    blacklist={"noisy", "term"},
)

filter = SpanFilter(config)

kept, dropped = filter.filter(spans, notes_map)
# kept: list of spans that passed all filters
# dropped: list of spans with drop_reason added
```

### Merging

#### `merge_predictions` / `deduplicate_spans`

Combine and deduplicate predictions from multiple sources.

```python
from snomed_ct_entity_linking.merging import merge_predictions, deduplicate_spans

# Merge from multiple detectors
gliner_preds = [{"note_id": "1", "start": 0, "end": 10, "text": "chest pain"}]
aho_preds = [{"note_id": "1", "start": 5, "end": 15, "text": "pain and fever"}]

merged = merge_predictions(
    [gliner_preds, aho_preds],
    ["gliner", "aho"],
)

# Deduplicate overlapping spans
kept, removed_count = deduplicate_spans(merged, strategy="longest_wins")
```

### Blacklist

#### `generate_blacklist` / `load_blacklist`

Generate and use blacklists for low-precision terms.

```python
from snomed_ct_entity_linking.blacklist import (
    generate_blacklist,
    save_blacklist,
    load_blacklist,
    filter_by_blacklist,
)

# Generate blacklist from predictions vs gold
blacklist = generate_blacklist(
    predictions,
    gold_annotations,
    precision_threshold=0.5,
    min_occurrences=5,
)

# Save/load
save_blacklist(blacklist, "data/blacklist.json")
blacklist = load_blacklist("data/blacklist.json")

# Filter predictions
kept, removed = filter_by_blacklist(predictions, blacklist)
```

### Data Loading

#### RF2 and PhysioNet utilities

```python
from snomed_ct_entity_linking.data import (
    extract_snomed_terms,
    save_to_parquet,
    load_terms_from_parquet,
    load_notes,
    load_annotations,
    extract_surface_forms,
)

# Extract SNOMED terms
terms = extract_snomed_terms(concept_file, description_file)
save_to_parquet(terms, "data/terms.parquet")

# Load PhysioNet data
notes = load_notes("data/train_notes.csv")
annotations = load_annotations("data/train_annotations.csv")

# Extract surface forms for Aho-Corasick
surface_forms = extract_surface_forms(notes, annotations, min_length=2)
```

### Indexing

#### `SnomedIndexBuilder`

Build KRISSBERT vector index in Qdrant.

```python
from snomed_ct_entity_linking.indexing import (
    SnomedIndexBuilder,
    load_snomed_terms_for_indexing,
    load_train_mentions_with_context,
    load_athena_synonyms,
    generate_ontology_pseudosentences,
)
from snomed_ct_entity_linking.embedding import KrissbertEncoder
from snomed_ct_entity_linking.vector_store import connect_qdrant

# Load data
terms_df = load_snomed_terms_for_indexing("data/terms.parquet")
train_df = load_train_mentions_with_context(notes_path, annotations_path)

# Build index
encoder = KrissbertEncoder()
client = connect_qdrant()

builder = SnomedIndexBuilder(encoder, client, "snomed_krissbert")
count = builder.build(
    terms_df,
    train_df=train_df,
    batch_size=256,
    recreate_collection=True,
)
```

---

## Configuration

Configuration is loaded from `config/config.yaml`:

```python
from snomed_ct_entity_linking.config import load_config

config = load_config()

# Access settings
print(config.models.krissbert)
print(config.infrastructure.qdrant_url)
print(config.api.gliner_threshold)
```

Override with environment variable:

```bash
CONFIG_PATH=/path/to/config.yaml python script.py
```

---

## API Reference

### Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Health check |
| POST | `/link` | Link mentions in a note |
| POST | `/link-batch` | Link mentions in multiple notes |
| POST | `/link-text` | Link a single term/phrase |

### Request/Response Models

```python
from snomed_ct_entity_linking.api.models import (
    LinkRequest,
    LinkResponse,
    LinkTextRequest,
    LinkTextResponse,
    LinkedSpan,
    CandidateResponse,
)
```

---

## Package Structure

```
snomed_ct_entity_linking/
├── api/                    # FastAPI REST API
│   ├── main.py            # App + endpoints
│   ├── models.py          # Pydantic schemas
│   ├── pipeline.py        # EntityLinkingPipeline orchestrator
│   └── dependencies.py    # Dependency injection
├── cli/                    # CLI entry points
│   ├── extract_terms.py
│   ├── build_index.py
│   ├── generate_blacklist.py
│   └── extract_surface_forms.py
├── config/                 # Configuration
│   ├── config.py          # Config dataclasses
│   └── config.yaml        # Default settings
├── mention_detection.py    # Gliner + AhoCorasickSpotter
├── entity_linking.py       # EntityLinker
├── embedding.py            # KrissbertEncoder
├── vector_store.py         # Qdrant operations
├── indexing.py             # SnomedIndexBuilder
├── preprocessing.py        # SpanFilter
├── merging.py              # Span deduplication
├── blacklist.py            # Blacklist generation
├── data.py                 # Data loading utilities
├── types.py                # Dataclass definitions
├── constants.py            # Constants
└── utils.py                # Helper functions
```

---

## Types

Key dataclasses defined in `types.py`:

```python
from snomed_ct_entity_linking.types import (
    GlinerPrediction,      # GLiNER output
    LinkingCandidate,      # SNOMED candidate with score
    LinkedMention,         # Mention with candidates
    IndexedTerm,           # Term for vector indexing
)
```

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `CONFIG_PATH` | Built-in config | Path to config.yaml |
| `SURFACE_FORMS_PATH` | - | Surface forms JSON for Aho-Corasick |
| `BLACKLIST_PATH` | - | Blacklist JSON for filtering |
| `GLINER_THRESHOLD` | `0.5` | GLiNER confidence threshold |
| `TOPK` | `10` | Candidates per mention |
| `HOST` | `0.0.0.0` | API server host |
| `PORT` | `8000` | API server port |
