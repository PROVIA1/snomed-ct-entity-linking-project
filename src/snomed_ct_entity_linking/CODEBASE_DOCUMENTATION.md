# SNOMED-CT Entity Linking Library - Complete Codebase Documentation

This document provides a comprehensive explanation of every piece of code in this repository. It's designed to make you understand the entire system, from high-level architecture to individual functions.

---

## Table of Contents

1. [What This Library Does (The Big Picture)](#1-what-this-library-does-the-big-picture)
2. [Complete Pipeline Flow Chart](#2-complete-pipeline-flow-chart)
3. [Project Structure](#3-project-structure)
4. [Configuration System](#4-configuration-system)
5. [Mention Detection Module](#5-mention-detection-module)
6. [Concept Linking Module](#6-concept-linking-module)
7. [The Main Pipeline](#7-the-main-pipeline)
8. [SNOMED Graph Module](#8-snomed-graph-module)
9. [Indexing Module (Building the Search Index)](#9-indexing-module-building-the-search-index)
10. [Evaluation Module](#10-evaluation-module)
11. [REST API](#11-rest-api)
12. [Data Flow Deep Dive](#12-data-flow-deep-dive)
13. [Key Algorithms Explained](#13-key-algorithms-explained)

---

## 1. What This Library Does (The Big Picture)

### The Problem
You have clinical text like:
```
"Patient presents with chest pain and shortness of breath.
History of myocardial infarction."
```

You want to:
1. **Find medical mentions** ("chest pain", "shortness of breath", "myocardial infarction")
2. **Link them to SNOMED-CT concepts** (standardized medical codes)

### The Solution
This library is an **Entity Linking Pipeline** that:

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        ENTITY LINKING PIPELINE                          │
│                                                                         │
│   Clinical Text ─────► Mention Detection ─────► Concept Linking ─────► │
│                                                                         │
│   "chest pain..."      ["chest pain",         [22298006: "Chest pain   │
│                         "shortness of          (finding)",              │
│                         breath"]               267036007: "Dyspnea"...] │
└─────────────────────────────────────────────────────────────────────────┘
```

### Why KRISSBERT?
KRISSBERT is a specialized medical language model that:
- Was trained on PubMed and UMLS medical data
- Uses **entity markers** (`<ENT>` and `</ENT>`) to explicitly mark where entities are
- Captures **context** around mentions for better disambiguation

Example: "chest pain" in "patient presents with <ENT> chest pain </ENT> and fever"
encodes differently than just "chest pain" alone.

---

## 2. Complete Pipeline Flow Chart

Here's the complete data flow through the system:

```
                                 CLINICAL TEXT
                                      │
                                      ▼
                    ┌─────────────────────────────────┐
                    │      MENTION DETECTION          │
                    │                                 │
                    │  ┌──────────────┐ ┌──────────┐  │
                    │  │   GLiNER     │ │Dictionary│  │
                    │  │  Detector    │ │ Spotter  │  │
                    │  │ (ML-based)   │ │(Aho-Cor.)│  │
                    │  └──────┬───────┘ └────┬─────┘  │
                    │         │              │        │
                    │         └──────┬───────┘        │
                    │                ▼                │
                    │         merge_spans()           │
                    │                │                │
                    │                ▼                │
                    │      deduplicate_overlapping()  │
                    │                │                │
                    │                ▼                │
                    │        MentionCleanup           │
                    │        (filter false positives) │
                    └────────────────┬────────────────┘
                                     │
                                     ▼
                          List[DetectedMention]
                          (start, end, text, score)
                                     │
                                     ▼
                    ┌─────────────────────────────────┐
                    │       CONCEPT LINKING           │
                    │                                 │
                    │  For each mention:              │
                    │                                 │
                    │  1. Extract context window      │
                    │     "...presents with"          │
                    │     + "<ENT> chest pain </ENT>" │
                    │     + "and shortness..."        │
                    │                                 │
                    │  2. Embed with KRISSBERT        │
                    │     text → [768-dim vector]     │
                    │                                 │
                    │  3. Search Qdrant               │
                    │     (find similar concept vecs) │
                    │                                 │
                    │  4. Deduplicate by concept_id   │
                    │     (keep best score per concept)│
                    │                                 │
                    └────────────────┬────────────────┘
                                     │
                                     ▼
                          List[LinkedEntity]
                          (mention + SNOMED concepts)
                                     │
                                     ▼
                           ┌─────────────────┐
                           │  ExtractionResult │
                           │  - entities       │
                           │  - timing stats   │
                           └─────────────────┘
```

---

## 3. Project Structure

The repository has two main areas:
1. **Production Library** (`src/snomed_ct_entity_linking/`) - Polished, installable Python package
2. **Research Scripts** (`stage_1/`, `stage_2/`) - Standalone experimentation scripts

### Production Library

```
src/snomed_ct_entity_linking/
│
├── __init__.py                 # Package exports
├── config.py                   # Configuration management (YAML + env)
├── pipeline.py                 # Main EntityLinkingPipeline class
│
├── configs/                    # Default configuration bundled with package
│   ├── __init__.py            # Package marker
│   └── default_config.yaml    # Default settings (fallback if no user config)
│
├── mention_detection/          # Stage 1: Find medical terms in text
│   ├── types.py               # DetectedMention, CleanupResult dataclasses
│   ├── gliner_detector.py     # ML-based NER using GLiNER model
│   ├── dictionary_spotter.py  # Aho-Corasick dictionary matching
│   ├── span_merger.py         # Merge/deduplicate overlapping spans
│   ├── cleanup.py             # Filter false positives (sections, stopwords)
│   └── blacklist.py           # Load/save blacklist terms
│
├── concept_linking/           # Stage 2: Map mentions to SNOMED concepts
│   ├── types.py              # ConceptMatch, LinkingResult dataclasses
│   ├── utils.py              # Shared utilities (markers, context extraction)
│   ├── embedder.py           # KRISSBERT embedding generation
│   └── linker.py             # ConceptLinkerService (search + dedup)
│
├── snomed/                    # SNOMED-CT graph operations
│   └── graph.py              # SnomedService for hierarchy navigation
│
├── indexing/                  # Build the Qdrant search index
│   ├── extract_terms.py      # Extract terms from RF2 release
│   ├── build_index.py        # Create Qdrant collection + embed terms
│   └── generate_blacklist.py # Generate blacklist from training data
│
├── evaluation/               # Metrics for measuring performance
│   └── metrics.py            # CharSpanEvaluator, IoU calculations
│
└── api/                      # REST API (FastAPI)
    ├── config.py            # API-specific settings
    ├── main.py              # FastAPI app + lifespan management
    ├── models/              # Request/Response Pydantic models
    │   ├── requests.py
    │   └── responses.py
    └── routers/             # API endpoints
        ├── health.py        # GET /health
        ├── extract.py       # POST /extract (full pipeline)
        ├── mentions.py      # POST /mentions (NER only)
        ├── link.py          # POST /link (linking only)
        └── concepts.py      # GET /concepts/{id} (SNOMED lookup)
```

---

## 4. Configuration System

### Files: `config.py` + `configs/default_config.yaml`

Simple config loading:
- **Path provided** → Load it (error if not found)
- **No path** → Use package default

Environment variables can override any setting after loading.

```python
from snomed_ct_entity_linking.config import load_config, get_config

# Use package default (no config file needed)
config = get_config()

# Or load a specific config file (errors if not found)
config = load_config("/path/to/my/config.yaml")
```

```bash
# Override settings via environment variables
export QDRANT_URL="http://qdrant.example.com:6333"
export TOP_K=10
```

### Configuration Classes

```python
class Config(BaseModel):
    """Root configuration - contains all settings"""
    qdrant: QdrantConfig      # Vector database settings
    models: ModelConfig       # ML model paths
    search: SearchConfig      # Search parameters
    processing: ProcessingConfig  # Batch size, device
    gliner: GlinerConfig      # GLiNER detector settings
    pipeline: PipelineConfig  # Feature flags
    api: ApiConfig           # API server settings
    data: DataConfig         # Data paths for indexing/setup
```

### Key Settings Explained

| Setting | What It Controls | Default |
|---------|-----------------|---------|
| `qdrant.url` | Where Qdrant is running | `http://localhost:6333` |
| `qdrant.collection` | Name of the vector collection | `snomed_krissbert` |
| `qdrant.timeout` | Connection timeout in seconds | `180` |
| `models.krissbert` | HuggingFace model ID for embeddings | `microsoft/BiomedNLP-KRISSBERT-PubMed-UMLS-EL` |
| `models.gliner_path` | Path to GLiNER model | `null` (auto-download) |
| `search.context_window` | How many words of context each side | `10` |
| `search.fetch_limit` | Candidates to fetch for dedup | `5000` |
| `search.top_k` | Final candidates to return | `5` |
| `processing.batch_size` | Embedding batch size | `256` |
| `processing.device` | Inference device | `null` (auto-detect) |
| `gliner.threshold` | Confidence threshold for GLiNER | `0.5` |
| `gliner.max_chars` | Max characters per chunk | `8000` |
| `gliner.overlap` | Overlap between chunks | `800` |
| `search.max_length` | Max token length for embeddings | `128` |
| `pipeline.use_gliner` | Enable GLiNER detector | `true` |
| `pipeline.use_dictionary` | Enable dictionary spotter | `true` |
| `pipeline.use_context` | Enable context-aware linking | `true` |
| `api.host` | API server host | `0.0.0.0` |
| `api.port` | API server port | `8000` |
| `api.workers` | Number of uvicorn workers | `1` |
| `data.rf2_root` | SNOMED RF2 release directory | `null` |
| `data.terms_parquet` | terms.parquet path | `null` |
| `data.index_output_dir` | Index output directory | `null` |
| `data.train_annotations` | Training annotations CSV | `null` |
| `data.train_notes` | Training notes CSV | `null` |

### Environment Variable Overrides

| Env Variable | Maps To |
|--------------|---------|
| `QDRANT_URL` | `qdrant.url` |
| `QDRANT_API_KEY` | `qdrant.api_key` |
| `QDRANT_COLLECTION` | `qdrant.collection` |
| `KRISSBERT_MODEL` | `models.krissbert` |
| `GLINER_MODEL_PATH` | `models.gliner_path` |
| `DEVICE` | `processing.device` |
| `BATCH_SIZE` | `processing.batch_size` |
| `CONTEXT_WINDOW` | `search.context_window` |
| `FETCH_LIMIT` | `search.fetch_limit` |
| `TOP_K` | `search.top_k` |

### Usage Pattern

```python
from snomed_ct_entity_linking.config import get_config

# Works out of the box - uses package default
config = get_config()
model_name = config.models.krissbert  # "microsoft/BiomedNLP-KRISSBERT..."
top_k = config.search.top_k  # 5
```

---

## 5. Mention Detection Module

This is **Stage 1** - finding medical terms in text.

### 5.1 Types (`mention_detection/types.py`)

```python
@dataclass(frozen=True, slots=True)
class DetectedMention:
    """A detected medical mention span"""
    start: int          # Character offset where mention starts
    end: int            # Character offset where mention ends (exclusive)
    text: str           # The actual mention text
    score: float | None # Confidence (0-1), None if unknown
    source: str | None  # "gliner" or "ahocorasick"
```

**Why `frozen=True`?** Makes it immutable (hashable), so we can put mentions in sets.
**Why `slots=True`?** Memory optimization - uses less RAM per instance.

### 5.2 GLiNER Detector (`mention_detection/gliner_detector.py`)

GLiNER is a **neural NER model** that can detect entities based on a list of types.

```
┌─────────────────────────────────────────────────────────────┐
│                    GLiNER DETECTOR                          │
│                                                             │
│  Input: "Patient has chest pain and diabetes"              │
│                                                             │
│  1. Chunk long text (max 8000 chars with 800 overlap)       │
│                                                             │
│  2. For each chunk:                                         │
│     model.predict_entities(chunk, labels=["finding",...])   │
│                                                             │
│  3. Adjust offsets back to document level                   │
│                                                             │
│  4. Snap boundaries (trim whitespace/punctuation)           │
│                                                             │
│  5. Prune overlapping spans (keep higher score)             │
│                                                             │
│  Output: [DetectedMention(start=12, end=22, text="chest     │
│           pain", score=0.95, source="gliner")]              │
└─────────────────────────────────────────────────────────────┘
```

**Key Methods:**

- `load()` - Loads the GLiNER model and entity types from files
- `detect(text)` - Main detection method, returns list of mentions
- `_chunk_text(text)` - Splits long documents into overlapping chunks
- `_snap_span(text, start, end)` - Trims punctuation/whitespace from boundaries
- `_prune_overlapping_spans(mentions)` - Removes overlaps, keeps best

**Why Chunking?**
GLiNER has a max input length (~8000 chars). Long clinical notes must be split.
The overlap (800 chars) ensures we don't miss entities at chunk boundaries.

### 5.3 Dictionary Spotter (`mention_detection/dictionary_spotter.py`)

Uses **Aho-Corasick algorithm** for fast dictionary matching.

```
┌─────────────────────────────────────────────────────────────┐
│                  AHO-CORASICK ALGORITHM                     │
│                                                             │
│  Surface Forms Dictionary:                                  │
│  ["chest pain", "myocardial infarction", "diabetes", ...]   │
│                                                             │
│  Build Automaton (preprocessing):                           │
│     Creates a state machine for efficient multi-pattern     │
│     string matching in O(n) time!                           │
│                                                             │
│  Search:                                                    │
│     Single pass through text finds ALL matches              │
│     Much faster than searching for each term separately     │
│                                                             │
│  Post-processing:                                           │
│     - Check word boundaries (don't match "chest pain" in    │
│       "enchest painsomething")                              │
│     - Normalize whitespace                                  │
│     - Remove duplicates                                     │
└─────────────────────────────────────────────────────────────┘
```

**Key Methods:**

- `load_surface_forms(path)` - Load dictionary from JSON/text file
- `build_automaton()` - Build the Aho-Corasick state machine
- `spot(text)` - Find all dictionary matches in text
- `_normalize_text(text)` - Collapse whitespace, track position mapping
- `_is_word_boundary(text, start, end)` - Check if match is at word boundaries

**Why Position Mapping?**
Clinical text has irregular whitespace. We normalize it for matching but need to map
back to original positions for output.

### 5.4 Span Merger (`mention_detection/span_merger.py`)

Combines results from GLiNER and Dictionary Spotter.

```python
# The problem: Both detectors might find the same entity
# GLiNER: (start=10, end=20, text="chest pain", score=0.9)
# Dict:   (start=10, end=20, text="chest pain", score=1.0)
#
# We need to merge and deduplicate!

def merge_spans(*span_lists, deduplicate=True) -> list[DetectedMention]:
    """Combine multiple span lists into one"""
    all_spans = []
    for span_list in span_lists:
        all_spans.extend(span_list)

    if deduplicate:
        all_spans = deduplicate_exact(all_spans)  # Remove same (start,end)

    return sorted(all_spans, key=lambda m: (m.start, m.end))
```

**Three Deduplication Strategies:**

1. **`deduplicate_exact()`** - Remove exact duplicates (same start, end)
2. **`deduplicate_overlapping()`** - Remove overlaps, keeping longest or highest score
3. **`merge_adjacent_spans()`** - Merge nearby spans (rarely used)

### 5.5 Mention Cleanup (`mention_detection/cleanup.py`)

Filters out **false positives** using rules:

```
┌─────────────────────────────────────────────────────────────┐
│                    CLEANUP FILTERS                          │
│                                                             │
│  ❌ Punctuation/whitespace only ("...", "   ")              │
│  ❌ Anonymization markers ("___" in MIMIC data)             │
│  ❌ Digits only ("123", "45")                               │
│  ❌ Stopwords ("the", "and", "is")                          │
│  ❌ Blacklisted terms (from blacklist.json)                 │
│  ❌ Lab value patterns ("Na-139", "HCT-Hct-35")             │
│  ❌ Section headers ("Discharge Medications:")              │
│  ❌ Mentions in excluded sections (medication lists)        │
│                                                             │
│  Order: Cheapest filters first (for performance)            │
└─────────────────────────────────────────────────────────────┘
```

**Section Handling:**
Clinical notes have sections like "Medications on Admission:" that list drug names.
These are often detected as mentions but are noisy, so we skip them.

```python
EXCLUDE_SECTIONS = {
    "medications on admission:",
    "discharge medications:",
}
```

---

## 6. Concept Linking Module

This is **Stage 2** - mapping mentions to SNOMED-CT concepts.

### 6.1 Shared Utilities (`concept_linking/utils.py`)

Contains constants and functions used across the module:

```python
# Entity markers - special tokens that wrap the mention
ENT_START = "<ENT>"
ENT_END = "</ENT>"

# Example: "patient has <ENT> chest pain </ENT> and fever"
# The model learns to focus on what's between the markers

def build_query(mention, left_context="", right_context="") -> str:
    """Build KRISSBERT-style query with context and markers"""
    # Input: mention="chest pain", left="patient has", right="and fever"
    # Output: "patient has <ENT> chest pain </ENT> and fever"

def extract_context_window(text, start, end, window_words=10):
    """Extract N words before and after a mention"""
    # Returns: (left_context, mention_text, right_context)
```

**Semantic Type Mapping:**

SNOMED concepts have semantic tags like "disorder", "finding", "procedure".
The library groups related types:

```python
TYPE_TO_PARENT = {
    "disorder": "finding",      # disorder → finding
    "clinical finding": "finding",
    "procedure": "procedure",
    "regime/therapy": "procedure",  # therapy → procedure
    "body structure": "body structure",
    "morphologic abnormality": "body structure",
}
```

### 6.2 KRISSBERT Embedder (`concept_linking/embedder.py`)

Generates **dense vector embeddings** from text using KRISSBERT.

```
┌─────────────────────────────────────────────────────────────┐
│                   KRISSBERT EMBEDDER                        │
│                                                             │
│  1. Load Model:                                             │
│     - AutoTokenizer.from_pretrained("microsoft/...")        │
│     - AutoModel.from_pretrained("microsoft/...")            │
│     - Add <ENT> and </ENT> as special tokens               │
│     - Resize embeddings to fit new tokens                   │
│                                                             │
│  2. Embed Text:                                             │
│     - Tokenize: ["patient", "has", "<ENT>", "chest", ...]   │
│     - Run through transformer                               │
│     - Take CLS token (first token) as embedding             │
│     - L2 normalize (unit length)                            │
│                                                             │
│  Output: 768-dimensional unit vector                        │
└─────────────────────────────────────────────────────────────┘
```

**Key Methods:**

- `load()` - Load model + tokenizer + add special tokens
- `embed(texts, batch_size)` - Embed multiple texts efficiently
- `embed_mention(mention, left_context, right_context)` - Convenience method

**Why L2 Normalization?**
Makes all vectors unit length, so cosine similarity equals dot product.
Qdrant can use dot product (faster) instead of cosine similarity.

### 6.3 Concept Linker Service (`concept_linking/linker.py`)

The main class that **links mentions to SNOMED concepts**.

```
┌─────────────────────────────────────────────────────────────┐
│                 ConceptLinkerService                        │
│                                                             │
│  Components:                                                │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐         │
│  │ KRISSBERT   │  │   Qdrant    │  │   Config    │         │
│  │   Model     │  │   Client    │  │  Settings   │         │
│  └─────────────┘  └─────────────┘  └─────────────┘         │
│                                                             │
│  Main Methods:                                              │
│  - link(mention) → single mention, no context               │
│  - link_with_context(mention, left, right) → with context   │
│  - link_from_document(text, start, end) → auto-extract ctx  │
│  - link_batch(mentions) → multiple mentions at once         │
└─────────────────────────────────────────────────────────────┘
```

**The Search and Dedupe Algorithm:**

```python
def _search_and_dedupe(query_vector, top_k, semantic_types=None):
    """
    1. Search Qdrant for similar vectors
       - Fetch MANY candidates (5000 default)
       - Each hit is a SNOMED term (synonym)
       - Same concept may have multiple synonyms → multiple hits

    2. Deduplicate by concept_id
       - Group hits by concept_id
       - Keep only the HIGHEST scoring hit per concept
       - Why? We want unique concepts, not duplicate synonyms

    3. Return top_k concepts
       - Sort by score
       - Return the best K distinct concepts
    """
```

**Visual Example:**

```
Query: "heart attack"

Qdrant Returns (5000 hits):
┌───────────────────┬─────────────┬───────┐
│ Term (synonym)    │ concept_id  │ score │
├───────────────────┼─────────────┼───────┤
│ myocardial infarc.│ 22298006    │ 0.92  │
│ heart attack      │ 22298006    │ 0.95  │ ← same concept!
│ MI                │ 22298006    │ 0.88  │ ← same concept!
│ cardiac event     │ 123456789   │ 0.85  │
│ chest pain        │ 29857009    │ 0.82  │
└───────────────────┴─────────────┴───────┘

After Deduplication (keep best per concept):
┌───────────────────┬─────────────┬───────┐
│ Term              │ concept_id  │ score │
├───────────────────┼─────────────┼───────┤
│ heart attack      │ 22298006    │ 0.95  │ ← kept (best)
│ cardiac event     │ 123456789   │ 0.85  │
│ chest pain        │ 29857009    │ 0.82  │
└───────────────────┴─────────────┴───────┘
```

---

## 7. The Main Pipeline

### File: `pipeline.py`

The `EntityLinkingPipeline` orchestrates everything:

```python
class EntityLinkingPipeline:
    """
    End-to-end pipeline for SNOMED-CT entity linking.

    Combines:
    1. Mention detection (GLiNER + Aho-Corasick ensemble)
    2. Post-processing (merge, cleanup, blacklist filter)
    3. Concept linking (KRISSBERT dense search with context)
    """
```

### Pipeline Flow in Detail

```python
def extract(self, text, note_id=None, top_k=None, use_context=None):
    """Run the full extraction pipeline"""

    # Step 1: Detect mentions from all sources
    all_mentions = self._detect_all_mentions(text)
    # → Runs GLiNER.detect() + DictionarySpotter.spot()

    # Step 2: Merge and deduplicate
    merged = merge_spans(all_mentions, deduplicate=True)
    merged = deduplicate_overlapping(merged, strategy="highest_score")

    # Step 3: Cleanup (filter false positives)
    if self._mention_cleanup:
        cleanup_result = self._mention_cleanup.cleanup(merged, text)
        cleaned_mentions = cleanup_result.kept

    # Step 4: Link to concepts
    if use_context:
        # Context-aware: extract surrounding words for each mention
        for mention in cleaned_mentions:
            result = self._concept_linker.link_from_document(
                text=text,
                start=mention.start,
                end=mention.end,
                top_k=top_k,
            )
            # Build LinkedEntity from result
    else:
        # Batch mode: faster but no context
        mention_texts = [m.text for m in cleaned_mentions]
        results = self._concept_linker.link_batch(mention_texts, top_k=top_k)

    return ExtractionResult(entities=entities, ...)
```

### Output Types

```python
@dataclass
class LinkedEntity:
    """A fully linked entity with mention span and SNOMED concept"""
    start: int                      # Character offset
    end: int                        # Character offset
    mention: str                    # The detected text
    concept_id: str | None          # SNOMED-CT ID (top candidate)
    concept_term: str | None        # Preferred term
    concept_score: float | None     # Similarity score
    semantic_tag: str | None        # E.g., "finding", "procedure"
    candidates: list[ConceptMatch]  # All candidates ranked by score

@dataclass
class ExtractionResult:
    """Result of running the full extraction pipeline"""
    note_id: str | None             # Document identifier
    entities: list[LinkedEntity]    # All linked entities
    mentions_detected: int          # Count before cleanup
    mentions_after_cleanup: int     # Count after cleanup
    processing_time_ms: float       # Performance metric
```

---

## 8. SNOMED Graph Module

### File: `snomed/graph.py`

Provides **hierarchy navigation** for SNOMED-CT concepts.

```
┌─────────────────────────────────────────────────────────────┐
│                    SNOMED-CT HIERARCHY                      │
│                                                             │
│                    Clinical finding                         │
│                          │                                  │
│            ┌─────────────┼─────────────┐                    │
│            │             │             │                    │
│        Disorder       Finding      Disease                  │
│            │             │             │                    │
│     ┌──────┴──────┐      │             │                    │
│     │             │      │             │                    │
│  Heart         Lung   Chest pain   Infection               │
│  disease     disease                                        │
│     │                                                       │
│     │                                                       │
│  Myocardial                                                 │
│  infarction                                                 │
│                                                             │
│  SnomedService provides:                                    │
│  - get_concept(id) → full concept details                   │
│  - get_parents(id) → immediate parents                      │
│  - get_children(id) → immediate children                    │
│  - get_ancestors(id) → ALL ancestors (recursive)            │
│  - get_descendants(id) → ALL descendants (recursive)        │
└─────────────────────────────────────────────────────────────┘
```

**Loading the Graph:**

```python
# Fast loading from pre-serialized file (recommended)
service = SnomedService.from_serialized("full_concept_graph.gml")

# Slow loading from RF2 release files (initial creation only)
service = SnomedService.from_rf2("/path/to/rf2/folder")
service.save("full_concept_graph.gml")  # Save for fast loading later
```

---

## 9. Indexing Module (Building the Search Index)

This is how you populate Qdrant with SNOMED concepts for searching.

### 9.1 Extract Terms (`indexing/extract_terms.py`)

Parses SNOMED-CT RF2 release files to get terms:

```
┌─────────────────────────────────────────────────────────────┐
│                  RF2 TERM EXTRACTION                        │
│                                                             │
│  Input: SNOMED RF2 Release folder                           │
│         └── *_Description_*.txt (tab-separated)             │
│                                                             │
│  Processing:                                                │
│  1. Find Description file (prefer Snapshot + English)       │
│  2. Filter active descriptions only                         │
│  3. Extract semantic tag from FSN:                          │
│     "Myocardial infarction (disorder)" → "disorder"         │
│  4. Filter by semantic tags (finding, disorder, etc.)       │
│  5. Strip semantic tag from FSN for clean term              │
│  6. Remove noisy terms (bracketed, metadata)                │
│                                                             │
│  Output: terms.parquet                                      │
│         ┌───────────────┬─────────────────┬──────────┐     │
│         │ concept_id    │ term            │ sem_tag  │     │
│         ├───────────────┼─────────────────┼──────────┤     │
│         │ 22298006      │ Myocardial inf. │ disorder │     │
│         │ 22298006      │ Heart attack    │ disorder │     │
│         │ 29857009      │ Chest pain      │ finding  │     │
│         └───────────────┴─────────────────┴──────────┘     │
└─────────────────────────────────────────────────────────────┘
```

**Command:**
```bash
extract-terms --rf2-root /path/to/snomed/rf2 --output data/terms.parquet
```

### 9.2 Build Index (`indexing/build_index.py`)

Creates the Qdrant vector collection:

```
┌─────────────────────────────────────────────────────────────┐
│                    INDEX BUILDING                           │
│                                                             │
│  Inputs:                                                    │
│  - terms.parquet (from extract-terms)                       │
│  - Optional: training annotations (for context-aware index) │
│                                                             │
│  Process:                                                   │
│  1. Load terms                                              │
│  2. Wrap each term with entity markers:                     │
│     "chest pain" → "<ENT> chest pain </ENT>"                │
│                                                             │
│  3. Load KRISSBERT model                                    │
│  4. Add <ENT>/<ENT> tokens to tokenizer                     │
│                                                             │
│  5. Create Qdrant collection:                               │
│     - 768-dim dense vectors                                 │
│     - Cosine distance                                       │
│     - Payload indexes (concept_id, semantic_tag, source)    │
│                                                             │
│  6. For each batch of terms:                                │
│     - Embed with KRISSBERT                                  │
│     - Upsert to Qdrant with payload                         │
│                                                             │
│  Result: Qdrant collection "snomed_krissbert"               │
│          with ~2M+ vectors searchable in milliseconds       │
└─────────────────────────────────────────────────────────────┘
```

**Training Data Enhancement:**

If you provide training annotations, the indexer adds **contextualized terms**:

```
Training annotation: "patient has chest pain" at positions 12-22

Index text: "patient has <ENT> chest pain </ENT> and fever"
            (includes surrounding context!)

This helps the model learn that "chest pain" in clinical
context is different from "chest pain" in a furniture catalog.
```

**Command:**
```bash
build-index --terms data/terms.parquet --output-dir data/index \
    --annotations train_ann.csv --notes train_notes.csv
```

### 9.3 Generate Blacklist (`indexing/generate_blacklist.py`)

Creates a list of **low-precision terms** to filter:

```
┌─────────────────────────────────────────────────────────────┐
│                 BLACKLIST GENERATION                        │
│                                                             │
│  Formula:                                                   │
│  precision = matches / predictions                          │
│                                                             │
│  Blacklist if:                                              │
│  - precision < 15% (mostly wrong)                           │
│  - AND predictions > 5 (not a fluke)                        │
│                                                             │
│  Example:                                                   │
│  Term: "and"                                                │
│  - Predicted 500 times by detector                          │
│  - Matched gold only 10 times (2% precision)                │
│  - → BLACKLIST                                              │
│                                                             │
│  Term: "chest pain"                                         │
│  - Predicted 100 times                                      │
│  - Matched gold 85 times (85% precision)                    │
│  - → KEEP                                                   │
└─────────────────────────────────────────────────────────────┘
```

---

## 10. Evaluation Module

### File: `evaluation/metrics.py`

Provides metrics for measuring NER performance:

### Character-Level Metrics

```python
def char_level_metrics(text, pred_spans, true_spans):
    """
    For each CHARACTER in the text:
    - Is it marked in predictions? (pred_mask)
    - Is it marked in ground truth? (true_mask)

    Then calculate:
    - Precision = TP / (TP + FP)   # How accurate are predictions?
    - Recall = TP / (TP + FN)      # How complete are predictions?
    - F1 = harmonic mean           # Balance of both
    - IoU = TP / (TP + FP + FN)    # Intersection over Union
    """
```

**Visual Example:**

```
Text:     "Patient has chest pain and diabetes"
          0         1         2         3

Ground Truth:  ███████████████     ████████
               "chest pain"        "diabetes"
               (chars 12-22)       (chars 27-35)

Prediction:    █████████████████   ████████
               "chest pain and"    "diabetes"
               (chars 12-26)       (chars 27-35)

Character mask comparison:
- TP (correct): 10 + 8 = 18 chars
- FP (extra): 4 chars ("and ")
- FN (missed): 0 chars

Precision = 18 / 22 = 82%
Recall = 18 / 18 = 100%
```

### Span-Level Metrics

```python
def span_level_metrics(pred_spans, true_spans):
    """
    Exact Match: (start, end) must match exactly
    Partial Match: Any character overlap counts
    """
```

### Macro IoU (for Kaggle-style competitions)

```python
def macro_iou(user_annotations, target_annotations):
    """
    Per-class IoU, then average across all classes.
    Used in medical NER competitions.
    """
```

---

## 11. REST API

### Overview

```
┌─────────────────────────────────────────────────────────────┐
│                      REST API                               │
│                                                             │
│  Base URL: http://localhost:8000/api/v1                     │
│                                                             │
│  Endpoints:                                                 │
│  ┌─────────────────────────────────────────────────────────┐│
│  │ GET  /health         → Service status                  ││
│  │ POST /extract        → Full pipeline (NER + linking)   ││
│  │ POST /extract/batch  → Batch extraction                ││
│  │ POST /mentions       → NER only                        ││
│  │ POST /mentions/batch → Batch NER                       ││
│  │ POST /link           → Linking only (with context)     ││
│  │ POST /link/batch     → Batch linking                   ││
│  │ GET  /concepts/{id}  → SNOMED concept details          ││
│  │ GET  /concepts/{id}/parents    → Parent concepts       ││
│  │ GET  /concepts/{id}/children   → Child concepts        ││
│  │ GET  /concepts/{id}/ancestors  → All ancestors         ││
│  │ GET  /concepts/{id}/descendants → All descendants      ││
│  └─────────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────────┘
```

### API Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     FastAPI App                             │
│                                                             │
│  Lifespan (startup):                                        │
│  1. Create ThreadPoolExecutor (for blocking model calls)    │
│  2. Load EntityLinkingPipeline → app.state.pipeline         │
│  3. Load ConceptLinkerService → app.state.concept_linker    │
│  4. Load SnomedService → app.state.snomed_service           │
│                                                             │
│  Request Flow:                                              │
│  Request → Router → run_in_executor → Model → Response      │
│                     (offload blocking work to thread pool)  │
│                                                             │
│  Why ThreadPoolExecutor?                                    │
│  - FastAPI is async, but model inference is blocking        │
│  - Running blocking code in async would freeze the server   │
│  - ThreadPool allows concurrent request handling            │
└─────────────────────────────────────────────────────────────┘
```

### Example Requests

**Full Extraction (with context - default):**
```bash
curl -X POST http://localhost:8000/api/v1/extract \
  -H "Content-Type: application/json" \
  -d '{"text": "Patient has chest pain and diabetes"}'
```

**Full Extraction (without context):**
```bash
curl -X POST "http://localhost:8000/api/v1/extract?no_context=true" \
  -H "Content-Type: application/json" \
  -d '{"text": "Patient has chest pain and diabetes"}'
```

The `no_context` query parameter disables context-aware linking. By default, surrounding words are used to disambiguate mentions (better accuracy).

**Response:**
```json
{
  "entities": [
    {
      "start": 12,
      "end": 22,
      "mention": "chest pain",
      "concept": {
        "id": "29857009",
        "term": "Chest pain",
        "score": 0.95,
        "semantic_tag": "finding"
      },
      "candidates": [...]
    }
  ],
  "processing_time_ms": 45.2
}
```

**Linking with Pre-Extracted Context (advanced):**

Use `/link` when you already have mentions extracted and want to provide context separately:

```bash
curl -X POST http://localhost:8000/api/v1/link \
  -H "Content-Type: application/json" \
  -d '{
    "mentions": [{
      "text": "MI",
      "left_context": "patient has history of",
      "right_context": "and takes aspirin"
    }],
    "top_k": 5
  }'
```

Note: For most use cases, use `/extract` which automatically extracts context from the document.

---

## 12. Data Flow Deep Dive

### Complete Request-to-Response Flow

```
┌────────────────────────────────────────────────────────────────────────┐
│                         FULL DATA FLOW                                  │
│                                                                         │
│  1. INPUT                                                               │
│     "Patient presents with severe chest pain radiating to left arm."   │
│                                                                         │
│  2. MENTION DETECTION                                                   │
│                                                                         │
│     GLiNER.detect():                                                    │
│     ├─ Chunk text (if > 8000 chars)                                    │
│     ├─ Run neural NER                                                  │
│     └─ Returns: [("chest pain", 0.92), ("left arm", 0.78)]             │
│                                                                         │
│     DictionarySpotter.spot():                                          │
│     ├─ Build Aho-Corasick automaton from surface forms                 │
│     ├─ Scan text in single pass                                        │
│     └─ Returns: [("chest pain", 1.0), ("severe", 1.0)]                 │
│                                                                         │
│  3. MERGE & CLEAN                                                       │
│                                                                         │
│     merge_spans():                                                      │
│     └─ Combined: [("chest pain", 0.92), ("left arm", 0.78),            │
│                   ("chest pain", 1.0), ("severe", 1.0)]                │
│                                                                         │
│     deduplicate_overlapping():                                          │
│     └─ Deduped: [("chest pain", 1.0), ("left arm", 0.78),              │
│                  ("severe", 1.0)]                                       │
│                                                                         │
│     MentionCleanup.cleanup():                                          │
│     └─ Filtered: [("chest pain", 1.0), ("left arm", 0.78)]             │
│        (removed "severe" - too generic)                                │
│                                                                         │
│  4. CONCEPT LINKING (for "chest pain" at positions 29-39)              │
│                                                                         │
│     extract_context_window(text, 29, 39, window_words=10):             │
│     ├─ left_context: "Patient presents with severe"                    │
│     ├─ mention: "chest pain"                                           │
│     └─ right_context: "radiating to left arm"                          │
│                                                                         │
│     build_query():                                                      │
│     └─ "Patient presents with severe <ENT> chest pain </ENT>           │
│         radiating to left arm"                                          │
│                                                                         │
│     KRISSBERT.embed():                                                  │
│     ├─ Tokenize with special tokens                                    │
│     ├─ Run through transformer (768-dim output)                        │
│     ├─ Take CLS token                                                  │
│     └─ L2 normalize → [0.012, -0.034, 0.087, ...]  (768 dims)          │
│                                                                         │
│     Qdrant.search():                                                    │
│     ├─ Vector similarity search                                        │
│     ├─ Fetch 5000 candidates                                           │
│     └─ Each hit has: concept_id, term, semantic_tag, score             │
│                                                                         │
│     _search_and_dedupe():                                              │
│     ├─ Group by concept_id                                             │
│     ├─ Keep best score per concept                                     │
│     └─ Return top 5                                                     │
│                                                                         │
│  5. OUTPUT                                                              │
│                                                                         │
│     LinkedEntity:                                                       │
│     ├─ start: 29, end: 39                                              │
│     ├─ mention: "chest pain"                                           │
│     ├─ concept_id: "29857009"                                          │
│     ├─ concept_term: "Chest pain"                                      │
│     ├─ concept_score: 0.96                                             │
│     ├─ semantic_tag: "finding"                                         │
│     └─ candidates: [top 5 ConceptMatch objects]                        │
│                                                                         │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 13. Key Algorithms Explained

### 13.1 Aho-Corasick Algorithm

**What:** Multi-pattern string matching in O(n) time.

**Why:** If you have 1 million dictionary terms and want to find all matches in a document,
naive search is O(n * m * k) where n=text length, m=pattern length, k=num patterns.
Aho-Corasick is O(n + m + z) where z=number of matches.

**How:**
```
1. Build a trie (prefix tree) from all patterns
2. Add "failure links" for when a match fails
3. Scan text once, following trie edges
4. Report all matches in single pass
```

### 13.2 CLS Token Pooling

**What:** Using the first token's output as the sentence embedding.

**Why:** BERT-style models are trained with [CLS] token that captures sentence meaning.

```
Input:   [CLS] patient has chest pain [SEP]
          ↓
Hidden:  [h₀, h₁, h₂, h₃, h₄, h₅]
          ↓
Output:  h₀ (768 dims) ← use this as embedding
```

### 13.3 Cosine Similarity Search

**What:** Finding most similar vectors by angle, not distance.

**Formula:** `sim(A, B) = (A · B) / (||A|| * ||B||)`

**Why L2 normalize?** If vectors are unit length (||A|| = ||B|| = 1), then:
`sim(A, B) = A · B` (just dot product - faster!)

### 13.4 Deduplication by Concept ID

**Problem:** SNOMED has multiple synonyms per concept.
"Myocardial infarction", "Heart attack", "MI" → all same concept (22298006)

**Solution:**
```python
# Instead of returning 3 hits for the same concept:
candidates = {
    "22298006": best_score_hit,  # Keep only best
    "other_id": best_score_hit,
}
```

---

## Appendix: Configuration

### Default Config

The library ships with a default config at `configs/default_config.yaml`. No config file is needed for basic usage.

### Custom Config

To use a custom config:

```python
from snomed_ct_entity_linking.config import load_config

config = load_config("/path/to/my/config.yaml")
```

Or override specific settings via environment variables:

```bash
export QDRANT_URL="http://qdrant.example.com:6333"
export TOP_K=10
```

---

## Appendix: CLI Commands

All CLI commands use defaults from config. You can override via command-line arguments.

```bash
# Start the API server
uv run serve

# Extract terms from SNOMED RF2 release
# (uses data.rf2_root and data.terms_parquet from config, or specify explicitly)
uv run extract-terms
uv run extract-terms --rf2-root /path/to/rf2 --output terms.parquet

# Build Qdrant index
# (uses data.terms_parquet, data.index_output_dir from config, or specify explicitly)
uv run build-index
uv run build-index --terms terms.parquet --output-dir index/

# Generate blacklist from training predictions
uv run generate-blacklist --predictions preds.csv --gold gold.csv --output blacklist.json
```

---

## Appendix: Key Dependencies

| Package | Purpose |
|---------|---------|
| `torch` | PyTorch for neural networks |
| `transformers` | HuggingFace for KRISSBERT model |
| `qdrant-client` | Vector database client |
| `gliner` | Named Entity Recognition model |
| `pyahocorasick` | Aho-Corasick implementation |
| `snomed_graph` | SNOMED-CT hierarchy navigation |
| `fastapi` | REST API framework |
| `uvicorn` | ASGI server |
| `pydantic` | Data validation |
| `pandas` | Data manipulation |

---

This completes the comprehensive documentation. Every module, class, function, and algorithm has been explained in detail with visual diagrams and examples.
