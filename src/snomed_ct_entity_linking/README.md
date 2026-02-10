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

## Data Requirements

### User-Provided Data (Required)

You must provide the following raw data files:

| Data Source | Files | Description |
|-------------|-------|-------------|
| **SNOMED CT RF2** | `sct2_Concept_Snapshot_*.txt`<br>`sct2_Description_Snapshot_*.txt`<br>`sct2_Relationship_Snapshot_*.txt`<br>`sct2_TextDefinition_Snapshot_*.txt` | SNOMED CT International Release (RF2 format) |
| **PhysioNet** | `mimic-iv_notes_training_set.csv`<br>`train_annotations.csv` | Clinical notes with entity annotations |

### User-Provided Data (Optional)

| Data Source | Files | Description |
|-------------|-------|-------------|
| **Athena/OMOP** | `CONCEPT.csv`<br>`CONCEPT_RELATIONSHIP.csv` | Cross-vocabulary synonyms (ICD, RxNorm, etc.) |

### Library-Generated Artifacts

These files are created by the CLI commands:

| Artifact | Created By | Description |
|----------|------------|-------------|
| `terms.parquet` | `extract-terms` | SNOMED terms extracted from RF2 |
| `surface_forms.json` | `extract-surface-forms` | Surface forms for Aho-Corasick |
| Qdrant collection | `build-index` | KRISSBERT vector index |
| `train_predictions.csv` | `generate-predictions` | Predictions on training data |
| `blacklist.json` | `generate-blacklist` | Low-precision terms to filter |

---

## Setup Pipeline (Complete Walkthrough)

### Step 1: Configure Paths

Edit `src/snomed_ct_entity_linking/config/config.yaml` with your data paths:

```yaml
data:
  snomed:
    concept_file: "data/rf2/Snapshot/Terminology/sct2_Concept_Snapshot_INT_20251201.txt"
    description_file: "data/rf2/Snapshot/Terminology/sct2_Description_Snapshot-en_INT_20251201.txt"
    relationship_file: "data/rf2/Snapshot/Terminology/sct2_Relationship_Snapshot_INT_20251201.txt"
    text_definition_file: "data/rf2/Snapshot/Terminology/sct2_TextDefinition_Snapshot-en_INT_20251201.txt"

  physionet:
    train_notes: "data/mimic-iv_notes_training_set.csv"
    train_annotations: "data/train_annotations.csv"

  # Optional: Athena vocabulary for cross-vocabulary synonyms
  athena:
    concept_file: "data/athena/CONCEPT.csv"           # Set to null if not available
    relationship_file: "data/athena/CONCEPT_RELATIONSHIP.csv"

  terms_parquet: "data/terms.parquet"

models:
  gliner: "snomedproject/snomed-gliner"               # Or local path: "models/gliner"
  krissbert: "microsoft/BiomedNLP-KRISSBERT-PubMed-UMLS-EL"  # Or local path: "models/krissbert"

infrastructure:
  qdrant_url: "http://localhost:6333"
  qdrant_collection: "snomed_krissbert_v2"
```

### Step 2: Start Qdrant

```bash
docker run -p 6333:6333 -p 6334:6334 \
  -v $(pwd)/qdrant_storage:/qdrant/storage \
  qdrant/qdrant
```

### Step 3: Extract SNOMED Terms

Creates `terms.parquet` from RF2 files:

```bash
uv run extract-terms
```

**Input:** RF2 concept + description files
**Output:** `data/terms.parquet`

### Step 4: Extract Surface Forms

Creates `surface_forms.json` for Aho-Corasick dictionary matching:

```bash
uv run extract-surface-forms --output data/surface_forms.json
```

**Input:** PhysioNet notes + annotations
**Output:** `data/surface_forms.json`

### Step 5: Build Vector Index

Builds the KRISSBERT vector index in Qdrant:

```bash
uv run build-index --recreate
```

For faster testing (skips ontology pseudo-sentences, ~5x fewer entries):

```bash
uv run build-index --recreate --skip-ontology
```

**Input:**
- `terms.parquet` (from Step 3)
- PhysioNet notes + annotations (training prototypes)
- RF2 relationship files (ontology pseudo-sentences)
- Athena files (optional, skipped if not available)

**Output:** Qdrant collection with KRISSBERT vectors

### Step 6: Generate Predictions on Training Data

Run the mention detection pipeline on training notes:

```bash
uv run generate-predictions \
  --output data/train_predictions.csv \
  --surface-forms data/surface_forms.json \
  --split train
```

**Input:** Training notes + surface forms
**Output:** `data/train_predictions.csv`

### Step 7: Generate Blacklist

Compare predictions against gold annotations to identify low-precision terms:

```bash
uv run generate-blacklist \
  --predictions data/train_predictions.csv \
  --output data/blacklist.json \
  --precision-threshold 0.5 \
  --min-occurrences 5
```

**Input:**
- Predictions CSV (columns: `note_id`, `start`, `end`, `text`)
- Gold annotations (from config: `physionet.train_annotations`)

**Output:** `data/blacklist.json`

### Step 8: Configure API with All Artifacts

Update `config.yaml` with generated artifacts:

```yaml
api:
  surface_forms: "data/surface_forms.json"
  blacklist: "data/blacklist.json"
```

### Step 9: Start API Server

```bash
uv run serve
```

Or use environment variables:

```bash
SURFACE_FORMS_PATH=data/surface_forms.json BLACKLIST_PATH=data/blacklist.json uv run serve
```

### Step 10: Test the API

```bash
# Health check
curl http://localhost:8000/health | jq

# Link a single term
curl -X POST http://localhost:8000/link-text \
  -H "Content-Type: application/json" \
  -d '{"text": "myocardial infarction", "topk": 5}' | jq

# Link a clinical note (full pipeline)
curl -X POST http://localhost:8000/link \
  -H "Content-Type: application/json" \
  -d '{
    "note_id": "test-001",
    "text": "Patient presents with chest pain and shortness of breath."
  }' | jq
```

---

## CLI Commands Reference

### `extract-terms`

Extracts SNOMED terms from RF2 files.

```bash
uv run extract-terms
```

**Requires:** RF2 concept + description files configured in `config.yaml`
**Creates:** `data/terms.parquet`

### `extract-surface-forms`

Extracts surface forms from training annotations for Aho-Corasick matching.

```bash
uv run extract-surface-forms --output data/surface_forms.json --min-length 2
```

| Argument | Default | Description |
|----------|---------|-------------|
| `--output` | `data/surface_forms.json` | Output path |
| `--min-length` | `2` | Minimum surface form length |

**Requires:** PhysioNet notes + annotations
**Creates:** `surface_forms.json`

### `build-index`

Builds the KRISSBERT vector index in Qdrant.

```bash
uv run build-index --recreate --batch-size 256
```

| Argument | Default | Description |
|----------|---------|-------------|
| `--recreate` | `false` | Delete and recreate the collection |
| `--batch-size` | `256` | Batch size for encoding |
| `--skip-ontology` | `false` | Skip ontology pseudo-sentences (~5x fewer entries, faster for testing) |

**Requires:**
- `terms.parquet` (run `extract-terms` first)
- PhysioNet notes + annotations
- Qdrant running
- RF2 relationship files (for ontology pseudo-sentences, unless `--skip-ontology`)

**Creates:** Qdrant collection with vectors

### `generate-predictions`

Runs mention detection pipeline on training/test notes and saves predictions to CSV.

```bash
uv run generate-predictions \
  --output data/train_predictions.csv \
  --surface-forms data/surface_forms.json \
  --split train
```

| Argument | Default | Description |
|----------|---------|-------------|
| `--output` | Required | Output path for predictions CSV |
| `--split` | `train` | Data split: `train` or `test` |
| `--surface-forms` | None | Path to surface_forms.json for Aho-Corasick |
| `--gliner-threshold` | `0.5` | GLiNER confidence threshold |
| `--batch-size` | `1` | Notes to process at a time |

**Requires:**
- PhysioNet notes (train or test split)
- GLiNER model
- Surface forms JSON (optional but recommended)

**Creates:** Predictions CSV with columns: `note_id`, `start`, `end`, `text`

### `generate-blacklist`

Generates a blacklist of low-precision terms from predictions vs gold.

```bash
uv run generate-blacklist \
  --predictions predictions.csv \
  --output data/blacklist.json \
  --precision-threshold 0.5 \
  --min-occurrences 5
```

| Argument | Default | Description |
|----------|---------|-------------|
| `--predictions` | Required | Path to predictions CSV |
| `--output` | `data/blacklist.json` | Output path |
| `--precision-threshold` | `0.5` | Minimum precision |
| `--min-occurrences` | `5` | Minimum term occurrences |
| `--iou-threshold` | `0.5` | Span matching IoU |

**Requires:**
- Predictions CSV with columns: `note_id, start, end, text`
- Gold annotations (from config)

**Creates:** `blacklist.json`

### `serve`

Starts the REST API server.

```bash
uv run serve
```

Or with custom settings:

```bash
HOST=0.0.0.0 PORT=8080 uv run serve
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

# Link single term (no context, dictionary-style lookup)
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
```

### Span Filtering

```python
from snomed_ct_entity_linking import SpanFilter, SpanFilterConfig

config = SpanFilterConfig(
    filter_stopwords=True,
    filter_lab_values=True,
    filter_headers=True,
    blacklist={"noisy", "term"},
)

filter = SpanFilter(config)
kept, dropped = filter.filter(spans, notes_map)
```

### Merging Predictions

```python
from snomed_ct_entity_linking import merge_predictions, deduplicate_spans

merged = merge_predictions(
    [gliner_preds, aho_preds],
    ["gliner", "aho"],
)

kept, removed_count = deduplicate_spans(merged, strategy="longest_wins")
```

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `CONFIG_PATH` | Built-in | Path to config.yaml |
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

# Lint and format
uv run ruff check src/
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
│   ├── extract_terms.py   # RF2 → terms.parquet
│   ├── extract_surface_forms.py  # Annotations → surface_forms.json
│   ├── build_index.py     # Build Qdrant index
│   ├── generate_predictions.py  # Notes → predictions.csv
│   └── generate_blacklist.py    # Predictions → blacklist.json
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
