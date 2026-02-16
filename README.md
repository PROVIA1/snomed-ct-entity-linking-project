# SNOMED CT Entity Linking

An end-to-end pipeline for linking clinical text mentions to SNOMED CT concepts, developed in the context of the [SNOMED CT Entity Linking Challenge](https://physionet.org/content/snomed-ct-entity-challenge/1.1.0/). The pipeline detects medical entity spans in discharge summaries, links them to standardized SNOMED CT concept IDs, and optionally verifies and reranks concepts using an LLM agent.

---

## Background

The SNOMED CT Entity Linking Challenge provides a large corpus of de-identified clinical notes (from MIMIC-IV-Note) annotated with SNOMED CT Concept IDs. The task is to:

1. **Detect mention spans** in clinical text (e.g., "chest pain", "coronary artery ")
2. **Link each mention** to the correct SNOMED CT concept ID

The competition metric is **macro-averaged character-level IoU** across all SNOMED concepts.

---

## Pipeline Overview

The pipeline consists of three stages:

```
Clinical Note
     |
     v
+--------------------------+
| Stage 1: Span Detection  |   GatorTron / GLiNER / BioClinicalBERT
|  + Dictionary Spotter    |   + Aho-Corasick dictionary matching
+--------------------------+
     |
     v
+--------------------------+
| Stage 2: Concept Linking  |   KRISSBERT / SapBERT + Qdrant vector search
+--------------------------+
     |
     v
+--------------------------+
| Stage 3: Verification     |   LLM-based (Ollama / OpenAI / Anthropic / NVIDIA)
|  (optional)               |
+--------------------------+
     |
     v
  Predictions CSV
  (note_id, start, end, concept_id)
```

**Stage 1** identifies medical entity spans using a fine-tuned NER model combined with an Aho-Corasick dictionary spotter. Predictions are merged and deduplicated.

**Stage 2** encodes each detected mention with a biomedical language model, searches a Qdrant vector index of SNOMED CT terms, and assigns the best-matching concept ID.

**Stage 3** (optional) uses an LLM to verify uncertain concept assignments by reasoning over the clinical context, SNOMED hierarchy, and candidate concepts.

---

## Obtaining Data

Three data sources are required:

### 1. SNOMED CT Terminology (RF2)

Register at [SNOMED International](https://mlds.ihtsdotools.org/#/landing) and download the **International Edition in RF2 format**.

Place the extracted folder at:
```
research/data/snomedgraph/SnomedCT_InternationalRF2_PRODUCTION_20251101T120000Z/
```

The folder must contain `Snapshot/Terminology/` with Description, Relationship, and Concept files.

### 2. Challenge Dataset (PhysioNet)

Access the dataset at: https://physionet.org/content/snomed-ct-entity-challenge/1.1.0/

Requires a PhysioNet account and completion of data-use certifications.

Place the files at:
```
research/data/mimic-iv_notes_training_set.csv
research/data/train_annotations.csv
research/data/mimic-iv_notes_test_set.csv
research/data/test_annotations.csv
```

### 3. Athena/OMOP Vocabulary

Download the SNOMED vocabulary bundle from [Athena](https://athena.ohdsi.org/). Select at minimum the SNOMED vocabulary.

Place the files at:
```
research/data/athena/CONCEPT.csv
research/data/athena/CONCEPT_RELATIONSHIP.csv
```

---

## Quick Start

### Prerequisites

- **Python:** 3.12+
- **GPU:** NVIDIA GPU with CUDA (tested on RTX 4090, 16 GB VRAM)
- **Docker:** Required for Qdrant vector database
- **OS:** Ubuntu 24.04 LTS (tested)

### 1) Clone and install

```bash
git clone https://github.com/PROVIA1/snomed-ct-entity-linking-project.git
cd snomed-ct-entity-linking-project

python -m venv snomedenv
source snomedenv/bin/activate

pip install -r requirements.txt
```

Install PyTorch separately based on your CUDA version:
```bash
# Example for CUDA 12.x
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 2) Configure data paths

All data paths are configured in `research/config.yaml`. The default paths match the directory structure described in [Obtaining Data](#obtaining-data). Edit if your paths differ:

```yaml
data:
  snomed_rf2_dir: "research/data/snomedgraph/SnomedCT_InternationalRF2_PRODUCTION_20251101T120000Z"
  physionet:
    train_notes: "research/data/mimic-iv_notes_training_set.csv"
    train_annotations: "research/data/train_annotations.csv"
    test_notes: "research/data/mimic-iv_notes_test_set.csv"
    test_annotations: "research/data/test_annotations.csv"
  athena:
    concept_file: "research/data/athena/CONCEPT.csv"
    relationship_file: "research/data/athena/CONCEPT_RELATIONSHIP.csv"
  terms_parquet: "research/data/snomedgraph/terms.parquet"
```

The pipeline validates all paths at startup and exits with clear errors if any file is missing.

### 3) Run the pipeline

```bash
# One-time setup: start Qdrant, extract terms, build vector index
python research/scripts/run_full_pipeline.py --setup

# Run full pipeline (Stage 1 + Stage 2)
python research/scripts/run_full_pipeline.py

# Quick test with text input
python research/scripts/run_full_pipeline.py --text "Patient has chest pain and fever"
```

---

## Project Structure

```
snomed-ct-entity-linking-project/
├── README.md
├── requirements.txt
├── research/
│   ├── config.yaml                          # Central configuration (data paths, models, infra)
│   │
│   ├── data/                                # Data directory (gitignored)
│   │   ├── snomedgraph/                     # SNOMED CT RF2 + derived files
│   │   │   ├── SnomedCT_InternationalRF2_.../
│   │   │   └── terms.parquet                # Extracted SNOMED terms (auto-generated)
│   │   ├── athena/                          # OMOP vocabulary files
│   │   ├── preprocess_data/                 # SNOMED concept mappings (auto-generated)
│   │   ├── mimic-iv_notes_training_set.csv
│   │   ├── mimic-iv_notes_test_set.csv
│   │   ├── train_annotations.csv
│   │   └── test_annotations.csv
│   │
│   ├── models/                              # Trained model checkpoints (gitignored)
│   │   ├── gliner/final_model/
│   │   ├── gatortron_lora/final_model/
│   │   └── bioclinicalbert/
│   │
│   ├── results/                             # Pipeline outputs
│   │   ├── stage1_output/
│   │   ├── stage2_output/
│   │   └── stage3_output/
│   │
│   └── scripts/
│       ├── config.py                        # Configuration loader with validation
│       ├── run_full_pipeline.py              # Full pipeline orchestrator
│       │
│       ├── stage_1/                         # Stage 1: Span Detection
│       │   ├── run_stage1_pipeline.py       # Stage 1 orchestrator
│       │   ├── data.py                      # SNOMED concept mapping & dataset creation
│       │   ├── preprocess.py                # Span filtering & deduplication
│       │   ├── clean_annotations.py         # Filter inactive SNOMED concepts
│       │   ├── merge.py                     # Merge predictions from neural model and dictionary
│       │   ├── evaluate_ner_stage1_predictions.py
│       │   ├── Rule_based/
│       │   │   ├── ahocorasick_spotter.py   # Dictionary-based span detection
│       │   │   └── generate_blacklist.py    # Precision-based term filtering
│       │   ├── gatortron_lora/
│       │   │   ├── gatortron_trainer.py     # QLoRA fine-tuning
│       │   │   └── gatortron_inference.py
│       │   ├── Gliner/
│       │   │   ├── gliner_trainer.py
│       │   │   └── gliner_inference.py
│       │   └── bioclinicalbert/
│       │       ├── bioclinicalbert_trainer.py  # CRF-based training
│       │       └── bioclinicalbert_inference.py
│       │
│       ├── stage_2/                         # Stage 2: SNOMED Concept Linking
│       │   ├── run_stage2_pipeline.py       # Stage 2 orchestrator
│       │   ├── extract_snomed_terms.py      # Extract terms from RF2 to parquet
│       │   ├── krissbert_linker.py          # KRISSBERT-based linking
│       │   ├── sapbert_linker.py            # SapBERT-based linking
│       │   ├── index_qdrant_krissbert.py    # Build KRISSBERT vector index
│       │   ├── index_qdrant_sapbert_meanpool.py
│       │   └── enrich_candidates.py         # Enrich candidates with SNOMED metadata
│       │
│       ├── concept_id_verification_agent/   # Stage 3: LLM Verification
│       │   ├── run_verification.py          # Stage 3 orchestrator
│       │   ├── agent.py                     # Verification agent logic
│       │   ├── tools.py                     # SNOMED lookup tools for the agent
│       │   └── __init__.py
│       │
│       ├── evaluation.py                    # Core IoU evaluation (competition metric)
│       ├── eval_miou.py                     # Macro IoU CLI
│       ├── eval_a2kb.py                     # A2KB (end-to-end F1) CLI
│       ├── eval_d2kb.py                     # D2KB (disambiguation precision) CLI
│       ├── eval_topk.py                     # Recall@K and MRR CLI
│       ├── evaluation_analysis.py           # Error analysis utilities
│       ├── evaluation_scenarios.py          # What-if scenario analysis
│       └── test_evaluation.py               # Unit tests for evaluation
```

---

## Configuration

All paths and settings are centralized in `research/config.yaml`. The configuration loader (`research/scripts/config.py`) validates that all required files exist at startup.

```yaml
data:
  snomed_rf2_dir: "research/data/snomedgraph/SnomedCT_InternationalRF2_..."
  physionet:
    train_notes: "research/data/mimic-iv_notes_training_set.csv"
    # ... (all 4 PhysioNet files)
  athena:
    concept_file: "research/data/athena/CONCEPT.csv"
    relationship_file: "research/data/athena/CONCEPT_RELATIONSHIP.csv"
  terms_parquet: "research/data/snomedgraph/terms.parquet"

models:
  gliner: "snomedproject/snomed-gliner"              # HuggingFace model ID
  krissbert: "microsoft/BiomedNLP-KRISSBERT-PubMed-UMLS-EL"
  gliner_local: null                                  # Optional local model override

infrastructure:
  qdrant_url: "http://localhost:6333"
  qdrant_collection: "snomed_krissbert"
```

Helper functions in `config.py`:
- `load_config()` - Load and validate configuration
- `get_rf2_paths()` - Get SNOMED RF2 file paths (handles different release dates via glob)
- `get_physionet_paths()` - Get PhysioNet dataset paths
- `get_athena_paths()` - Get Athena/OMOP vocabulary paths
- `get_terms_parquet_path()` - Get extracted terms parquet path
- `get_model_config()` / `get_infrastructure_config()` - Get model and infra settings

---

## Running the Pipeline

### Full Pipeline

```bash
# Default: GatorTron (Stage 1) + KRISSBERT (Stage 2)
python research/scripts/run_full_pipeline.py

# Choose NER model for Stage 1
python research/scripts/run_full_pipeline.py --ner-model gliner
python research/scripts/run_full_pipeline.py --ner-model gatortron
python research/scripts/run_full_pipeline.py --ner-model bioclinicalbert

# Choose linker model for Stage 2
python research/scripts/run_full_pipeline.py --linker-model krissbert
python research/scripts/run_full_pipeline.py --linker-model sapbert

# Combine both
python research/scripts/run_full_pipeline.py --ner-model gliner --linker-model sapbert

# With Stage 3 verification
python research/scripts/run_full_pipeline.py --verify --verify-backend openai
python research/scripts/run_full_pipeline.py --verify --verify-backend ollama --verify-model qwen2.5:32b-instruct-q4_K_M

# Skip Stage 1 (reuse existing predictions)
python research/scripts/run_full_pipeline.py --skip-stage1

# Custom output path
python research/scripts/run_full_pipeline.py --output path/to/output.csv
```

### Text Mode

Extract entities from arbitrary text and link to SNOMED (uses GLiNER for extraction):

```bash
python research/scripts/run_full_pipeline.py --text "Patient has chest pain and fever"
python research/scripts/run_full_pipeline.py --text "chest pain" --linker-model sapbert
python research/scripts/run_full_pipeline.py --text "Patient has chest pain and fever" --verify --verify-backend ollama
```

### Stage 1 Only (Span Detection)

```bash
# Default (GatorTron)
python research/scripts/stage_1/run_stage1_pipeline.py

# Choose NER model
python research/scripts/stage_1/run_stage1_pipeline.py --ner-model gliner
python research/scripts/stage_1/run_stage1_pipeline.py --ner-model bioclinicalbert

# Text mode (GLiNER only)
python research/scripts/stage_1/run_stage1_pipeline.py --text "Patient has chest pain and fever"
```

Output: `research/results/stage1_output/stage1_predictions.csv`

### Stage 2 Only (Concept Linking)

```bash
# Default (KRISSBERT)
python research/scripts/stage_2/run_stage2_pipeline.py

# With explicit input
python research/scripts/stage_2/run_stage2_pipeline.py --input research/results/stage1_output/stage1_predictions.csv

# SapBERT linker
python research/scripts/stage_2/run_stage2_pipeline.py --linker-model sapbert

# Text mode
python research/scripts/stage_2/run_stage2_pipeline.py --text "myocardial infarction" --topk 5
```

Output: `research/results/stage2_output/linked_predictions.csv`

### Stage 3 (LLM Verification)

```bash
# Ollama (default, local)
python research/scripts/concept_id_verification_agent/run_verification.py --input stage2_output.csv

# OpenAI
python research/scripts/concept_id_verification_agent/run_verification.py --backend openai --input stage2_output.csv

# NVIDIA NIM (free API)
python research/scripts/concept_id_verification_agent/run_verification.py --backend nvidia --input stage2_output.csv

# Verify all predictions regardless of score
python research/scripts/concept_id_verification_agent/run_verification.py --input stage2_output.csv --verify-all

# Custom score threshold
python research/scripts/concept_id_verification_agent/run_verification.py --input stage2_output.csv --score-threshold 0.98
```

By default, Stage 3 only verifies predictions in the "uncertain zone" (0.96 <= score < 0.99).

### Setup and Indexing

```bash
# Full setup: start Qdrant, extract SNOMED terms, build vector index
python research/scripts/run_full_pipeline.py --setup

# Setup for a specific linker model
python research/scripts/run_full_pipeline.py --setup --linker-model sapbert
```

This will:
1. Check/start Qdrant via Docker
2. Extract SNOMED terms to `terms.parquet` (if missing)
3. Build the Qdrant vector index for the selected linker model (if missing)

---

## Model Options

### Stage 1: NER Models

| Model | Flag | Base Model | Method | Notes |
|-------|------|------------|--------|-------|
| **GatorTron** (default) | `--ner-model gatortron` | `UFNLP/gatortron-large` | QLoRA fine-tuning | Best overall NER performance |
| **GLiNER** | `--ner-model gliner` | `Ihor/gliner-biomed-large-v1.0` | Full fine-tuning | Span-based extraction, also used for text mode |
| **BioClinicalBERT** | `--ner-model bioclinicalbert` | `emilyalsentzer/Bio_ClinicalBERT` | Full fine-tuning + CRF | Token classification with CRF layer |

All NER models are combined with an **Aho-Corasick dictionary spotter** that provides high-recall term matching based on SNOMED synonyms. Predictions from the NER model and dictionary are merged, with a precision-based blacklist filtering low-quality dictionary matches.



### Stage 3: Verification Backends

| Backend | Flag | API Key | Notes |
|---------|------|---------|-------|
| **Ollama** (default) | `--verify-backend ollama` | None (local) | Requires `ollama serve` running locally |
| **OpenAI** | `--verify-backend openai` | `OPENAI_API_KEY` | GPT-4o, GPT-4o-mini, etc. |
| **Anthropic** | `--verify-backend anthropic` | `ANTHROPIC_API_KEY` | Claude models |
| **NVIDIA NIM** | `--verify-backend nvidia` | `NVIDIA_API_KEY` | Free API at https://build.nvidia.com |

---




### Prerequisite: Clean Annotations

Before training, generate cleaned annotation files (filters out inactive SNOMED concepts):

```bash
python research/scripts/stage_1/clean_annotations.py
```

This produces `train_annotations_cleaned.csv` and `test_annotations_cleaned.csv`.

---

## Evaluation

### Macro IoU (Competition Metric)

The primary metric: macro-averaged character-level IoU across all SNOMED concepts.

```bash
python research/scripts/eval_miou.py \
    --pred research/results/stage2_output/linked_predictions.csv \
    --gold research/data/test_annotations.csv

# With score threshold filtering
python research/scripts/eval_miou.py \
    --pred research/results/stage2_output/linked_predictions.csv \
    --gold research/data/test_annotations.csv \
    --score-threshold 0.98

# Evaluate across multiple thresholds
python research/scripts/eval_miou.py \
    --pred research/results/stage2_output/linked_predictions.csv \
    --gold research/data/test_annotations.csv \
    --thresholds
```

### A2KB (End-to-End F1)

Evaluates both span detection AND concept linking. Requires exact span match + correct concept ID for a true positive.

```bash
python research/scripts/eval_a2kb.py \
    research/results/stage2_output/linked_predictions.csv \
    research/data/test_annotations.csv
```

Reports micro precision/recall/F1 (corpus-level) and macro-F1 (document-level).

### D2KB (Disambiguation Precision)

Evaluates concept linking quality only for perfectly detected mentions (exact span match). Isolates linking performance from NER errors.

```bash
python research/scripts/eval_d2kb.py \
    research/results/stage2_output/linked_predictions.csv \
    research/data/test_annotations.csv
```

### Top-K Recall and MRR

Evaluates whether the correct concept appears in the top-K candidates (K=1, 5, 10, 20).

```bash
python research/scripts/eval_topk.py \
    --pred research/results/stage2_output/linked_predictions.csv \
    --gold research/data/test_annotations_cleaned.csv
```

Reports both end-to-end metrics (over all gold mentions) and linking-only metrics (conditioned on correct spans).

### What-if Scenario Analysis

Explores hypothetical improvements to understand performance upper bounds:

```bash
python research/scripts/evaluation_scenarios.py \
    research/results/stage2_output/linked_predictions.csv \
    research/data/test_annotations_cleaned.csv
```

Scenarios:
- **Perfect linking**: What if every predicted span had the correct concept?
- **No hallucinations**: What if all false-positive spans were removed?
- **Both**: Combined upper bound

### Stage 1 NER Evaluation

Evaluates span detection quality using nervaluate (strict, exact, partial, type matching):

```bash
python research/scripts/stage_1/evaluate_ner_stage1_predictions.py \
    --predictions research/results/stage1_output/stage1_predictions.csv \
    --ground_truth research/data/test_annotations_cleaned.csv \
    --notes research/data/mimic-iv_notes_test_set.csv
```

### Unit Tests

```bash
pytest research/scripts/test_evaluation.py -v
```
