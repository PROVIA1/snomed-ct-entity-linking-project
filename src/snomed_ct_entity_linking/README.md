# snomed_ct_entity_linking

A Python library for linking clinical text mentions to SNOMED CT concepts.

## Overview

This library provides a complete pipeline for clinical entity linking:

1. **Mention Detection**: Identify medical entities in text using GLiNER (neural NER) and Aho-Corasick (dictionary matching)
2. **Span Filtering**: Remove noise (stopwords, lab values, section headers)
3. **Entity Linking**: Map mentions to SNOMED CT concepts using KRISSBERT embeddings and Qdrant vector search

---

## Installation

```bash
# From project root
uv sync

# Or with pip
pip install -e .
```

---

## Quick Start

### 1. Start Qdrant

```bash
# Start Qdrant vector database (required for entity linking)
docker run -p 6333:6333 -p 6334:6334 \
  -v $(pwd)/qdrant_storage:/qdrant/storage \
  qdrant/qdrant
```

### 2. Build the Vector Index

```bash
# Extract SNOMED terms (if not already done)
uv run extract-terms

# Build KRISSBERT vector index in Qdrant
uv run build-index --recreate
```

### 3. Start the API Server

```bash
uv run serve
```

### 4. Test the API

```bash
# Health check
curl http://localhost:8000/health | jq

# Link a single term
curl -X POST http://localhost:8000/link-text \
  -H "Content-Type: application/json" \
  -d '{"text": "myocardial infarction", "topk": 5}' | jq

# Link a clinical note
curl -X POST http://localhost:8000/link \
  -H "Content-Type: application/json" \
  -d '{
    "note_id": "test-001",
    "text": "Patient presents with chest pain and shortness of breath. History of myocardial infarction."
  }' | jq
```

---

## CLI Commands

| Command | Description |
|---------|-------------|
| `uv run serve` | Start the REST API server |
| `uv run extract-terms` | Extract SNOMED terms from RF2 files to parquet |
| `uv run build-index` | Build KRISSBERT vector index in Qdrant |
| `uv run extract-surface-forms` | Extract surface forms for Aho-Corasick |
| `uv run generate-blacklist` | Generate blacklist from predictions |

### Command Details

```bash
# Extract SNOMED terms from RF2 files
uv run extract-terms

# Build vector index (--recreate deletes existing collection first)
uv run build-index --recreate
uv run build-index --batch-size 512

# Extract surface forms for dictionary matching
uv run extract-surface-forms --output data/surface_forms.json

# Generate blacklist from prediction errors
uv run generate-blacklist \
  --predictions predictions.csv \
  --gold gold_annotations.csv \
  --output data/blacklist.json \
  --precision-threshold 0.5 \
  --min-occurrences 5
```

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Health check with model status |
| `GET` | `/health/ready` | Readiness probe (503 if not ready) |
| `POST` | `/link` | Link mentions in a clinical note |
| `POST` | `/link-batch` | Link mentions in multiple notes |
| `POST` | `/link-text` | Link a single term/phrase |

### Example Requests

```bash
# Health check
curl http://localhost:8000/health

# Link single term (dictionary-style lookup)
curl -X POST http://localhost:8000/link-text \
  -H "Content-Type: application/json" \
  -d '{"text": "chest pain", "topk": 10}'

# Link clinical note (full pipeline: detect + filter + link)
curl -X POST http://localhost:8000/link \
  -H "Content-Type: application/json" \
  -d '{
    "note_id": "note-001",
    "text": "Patient has chest pain and shortness of breath. Underwent cardiac catheterization."
  }'

# Batch link multiple notes
curl -X POST http://localhost:8000/link-batch \
  -H "Content-Type: application/json" \
  -d '{
    "notes": [
      {"note_id": "1", "text": "Patient has fever and cough."},
      {"note_id": "2", "text": "Underwent appendectomy yesterday."}
    ]
  }'
```

---

## Python Library Usage

### Entity Linking

```python
from snomed_ct_entity_linking import EntityLinker

# Initialize (loads KRISSBERT + connects to Qdrant)
linker = EntityLinker()

# Link a single term (no context)
candidates = linker.link_text("myocardial infarction", topk=5)
for c in candidates:
    print(f"{c.concept_id}: {c.matched_term} ({c.score:.3f})")

# Link with type filtering
candidates = linker.link_text_filtered("appendectomy", "procedure", topk=5)

# Link mentions in a clinical note (with context)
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

### Mention Detection with GLiNER

```python
from snomed_ct_entity_linking import Gliner

gliner = Gliner(threshold=0.5)

predictions = gliner.predict(
    text="Patient has chest pain and fever.",
    labels=["procedure", "finding", "body structure"],
)

for p in predictions:
    print(f"{p.start}-{p.end}: {p.text} ({p.label}, score={p.score:.2f})")
```

### Dictionary Matching with Aho-Corasick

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

### Span Filtering

```python
from snomed_ct_entity_linking import SpanFilter, SpanFilterConfig

config = SpanFilterConfig(
    filter_stopwords=True,
    filter_anonymous=True,       # "___" patterns
    filter_punctuation=True,
    filter_digits_only=True,
    filter_lab_values=True,      # "Na-139" patterns
    filter_headers=True,         # Section headers
    filter_excluded_sections=True,
    blacklist={"noisy", "term"},
)

filter = SpanFilter(config)
kept, dropped = filter.filter(spans, notes_map)
```

### Merging Predictions

```python
from snomed_ct_entity_linking import merge_predictions, deduplicate_spans

# Merge from multiple detectors
gliner_preds = [{"note_id": "1", "start": 0, "end": 10, "text": "chest pain"}]
aho_preds = [{"note_id": "1", "start": 5, "end": 15, "text": "pain and fever"}]

merged = merge_predictions(
    [gliner_preds, aho_preds],
    ["gliner", "aho"],
)

# Deduplicate overlapping spans (longest wins)
kept, removed_count = deduplicate_spans(merged, strategy="longest_wins")
```

### KRISSBERT Encoding

```python
from snomed_ct_entity_linking import KrissbertEncoder

encoder = KrissbertEncoder()

# Encode with context: (left, mention, right) triples
triples = [("patient has", "chest pain", "and fever")]
vectors = encoder.encode(triples, batch_size=256)

# Encode terms without context
vectors = encoder.encode_terms(["myocardial infarction", "chest pain"])

print(f"Embedding dimension: {encoder.hidden_size}")  # 768
```

### Building the Index

```python
from snomed_ct_entity_linking import (
    KrissbertEncoder,
    SnomedIndexBuilder,
    load_snomed_terms_for_indexing,
    load_train_mentions_with_context,
)
from snomed_ct_entity_linking.vector_store import connect_qdrant

# Load data
terms_df = load_snomed_terms_for_indexing("data/terms.parquet")
train_df = load_train_mentions_with_context(
    "data/train_notes.csv",
    "data/train_annotations.csv",
)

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
print(f"Indexed {count:,} vectors")
```

### Blacklist Management

```python
from snomed_ct_entity_linking import (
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

---

## Configuration

Configuration is loaded from `config/config.yaml`:

```python
from snomed_ct_entity_linking import load_config

config = load_config()

# Access settings
print(config.models.krissbert)
print(config.infrastructure.qdrant_url)
print(config.api.gliner_threshold)
```

### Config File Structure

```yaml
data:
  snomed:
    concept_file: "data/rf2/Snapshot/Terminology/sct2_Concept_Snapshot_INT_20251201.txt"
    description_file: "data/rf2/Snapshot/Terminology/sct2_Description_Snapshot-en_INT_20251201.txt"
  physionet:
    train_notes: "data/mimic-iv_notes_training_set.csv"
    train_annotations: "data/train_annotations.csv"
  terms_parquet: "data/terms.parquet"

models:
  gliner: "snomedproject/snomed-gliner"
  krissbert: "microsoft/BiomedNLP-KRISSBERT-PubMed-UMLS-EL"

infrastructure:
  qdrant_url: "http://localhost:6333"
  qdrant_collection: "snomed_krissbert_v2"

api:
  gliner_threshold: 0.5
  gliner_labels: ["procedure", "finding", "body structure"]
  topk: 10
```

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `CONFIG_PATH` | Built-in config | Path to config.yaml |
| `SURFACE_FORMS_PATH` | - | Surface forms JSON for Aho-Corasick |
| `BLACKLIST_PATH` | - | Blacklist JSON for filtering |
| `GLINER_THRESHOLD` | `0.5` | GLiNER confidence threshold |
| `TOPK` | `10` | Candidates per mention |
| `HOST` | `0.0.0.0` | API server host |
| `PORT` | `8000` | API server port |

---

## Testing

```bash
# Run all tests
uv run pytest src/tests/ -v

# Run with coverage
uv run pytest src/tests/ --cov=snomed_ct_entity_linking

# Run specific test file
uv run pytest src/tests/test_mention_detection.py -v

# Lint check
uv run ruff check src/

# Format code
uv run ruff format src/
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
