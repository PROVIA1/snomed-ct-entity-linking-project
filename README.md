# SNOMED CT Entity Linking

This repository contains an implementation and experimental framework for SNOMED CT entity linking, developed in the context of the SNOMED CT Entity Linking Challenge. The challenge focuses on linking spans of clinical text to standardized concepts in the SNOMED CT ontology, using annotated discharge summaries derived from MIMIC-IV-Note.

The purpose of this project is to provide a structured foundation for exploring and evaluating various entity-linking approaches using the challenge dataset and the SNOMED CT terminology.

---

## Background

The SNOMED CT Entity Linking Challenge released a large corpus of de-identified clinical notes annotated with SNOMED CT Concept IDs. The task is to identify mention spans in clinical text and accurately link them to the correct concept in the SNOMED CT hierarchy.

---

## Obtaining Data

### 1. SNOMED CT Terminology

Access to SNOMED CT requires registration through SNOMED International.

Steps:

1. Create an account at:  
   https://www.snomed.org/get-snomed
2. Log into the MLDS (Member Licensing and Distribution Service).
3. Download the SNOMED CT International Edition in RF2 format.

Once you have obtained the SNOMED CT RF2 files, you can construct a graph representation of the terminology using the `snomed_graph` library:

https://github.com/VerataiLtd/snomed_graph/tree/main/snomed_graph

---

### 2. Challenge Dataset

The SNOMED CT Entity Linking Challenge dataset is hosted on PhysioNet: https://physionet.org/content/snomed-ct-entity-challenge/1.1.0/ 

Access requires:

- A PhysioNet account  
- Completion of required data-use certifications

---

## Instructions

This section shows how to reproduce the current project setup: load data, build the SNOMED graph, run mention detection

### 0) Prerequisites

#### Obtaining the SNOMED Data

Either get data from a team member, or [apply for access via the portal](https://mlds.ihtsdotools.org/#/landing) 
Once access is granted, download the SnometCT international edition ((Example Link)[https://conf.spaces.snomed.org/wiki/spaces/RMT/pages/308020041/SNOMED+CT+December+2025+International+Edition+-+SNOMED+International+Release+notes]). 

See below for where to place the data. 


- **Python:** 3.12.3
- **SNOMED CT RF2 release:** `SnomedCT_InternationalRF2_PRODUCTION_20251101T120000Z`
  - The RF2 folder name must match the release name exactly (required by the graph loader).
- **Data access:** You must have local access to:
  - SNOMED CT International Edition (RF2)
  - PhysioNet SNOMED CT Entity Linking Challenge dataset (v1.1.0)


#### Environment

The experiments in this repository were run on:

- Ubuntu 24.04 LTS
- NVIDIA GeForce RTX 4090 (CUDA 12.2, 16 GB VRAM)


### 1) Clone the repository

```bash
git clone https://github.com/PROVIA1/snomed-ct-entity-linking-project.git
cd snomed-ct-entity-linking-project
```

### 2) Create environment & install dependencies
(Optional) Create and activate a Python virtual environment.

Install the required Python dependencies for this project.
```bash
python -m pip install -r requirements.txt
```

#### PyTorch installation (recommended)

Install PyTorch separately depending on your setup.

CPU-only:

```bash
pip install torch torchvision torchaudio
```


### 3) Project structure overview

The repository is organized as follows:

```bash
snomed-ct-entity-linking-project/
├── requirements.txt
├── README.md
├── research/
│   ├── data/                                # This folder is added to .gitignore
│   │   ├── snomedgraph/                    # SNOMED CT RF2 files and constructed graph
│   │   │   ├── SnomedCT_InternationalRF2_PRODUCTION_20251101T120000Z/
│   │   │   └── full_concept_graph.gml
│   │   ├── mimic-iv_notes_training_set.csv
│   │   └── train_annotations.csv
│   │
│   ├── scripts/                            # Core pipeline scripts
│   │   ├── load_data.py                    # Dataset loading utilities
│   │   ├── load_snomed_graph.py            # SNOMED CT graph loading
│   │   ├── evaluation.py                   # Evaluation logic
│   │   │
│   │   ├── mention_detection/              # Mention detection
│   │   │   ├── finetuning-gpt-4/            # GPT-4 fine-tuning and evaluation
│   │   │   │   ├── prepare_finetune_dataset.py
│   │   │   │   ├── finetune_openai.py
│   │   │   │   └── evaluate_finetuned_model.py
│   │   │   │
│   │   │   ├── clinical_ner/               # Binary mention detection
│   │   │   │   ├── train_clinical_ner.py
│   │   │   │   ├── inference_clinical_ner.py
│   │   │   │   └── test_data_pipeline.py
│   │   │   │
│   │   │   ├── clinical_ner_with_type/     # NER with entity type prediction
│   │   │   │   ├── train_clinical_ner_type.py
│   │   │   │   ├── inference_clinical_ner_type.py
│   │   │   │   └── concept_type_extraction.py # Extract SNOMED concept types
│   │   │   │
│   │   │   └── gliner/                         #Finetune GLiNER
│   │   │       ├── gliner_trainer.py
│   │   │       ├── eval_gliner_spanlevel.py
│   │   │       └── eval_nervaluate_gliner.py
│   │   │
│   └── EDA-snomed.ipynb                    # Exploratory data analysis

```

### 4) Run the pipeline

#### Load data

To verify that the clinical notes and annotation files can be loaded correctly:

```bash
python research/scripts/load_data.py

```


#### SNOMED CT graph construction

The SNOMED CT terminology is represented as a graph. This graph can either be
constructed once from the RF2 release files or loaded from a previously
serialized version.

##### (One-time) Build the graph from RF2 files

This step is required only once and may take several minutes.

- **RF2 extraction:** The SNOMED CT RF2 download must be **unzipped/extracted**.  
  Place the extracted folder at:

  `research/data/snomedgraph/SnomedCT_InternationalRF2_PRODUCTION_20251101T120000Z/`


```bash
python research/scripts/load_snomed_graph.py
```
This will construct the graph from the RF2 files and save it to:

```
research/data/snomedgraph/full_concept_graph.gml
```


#### Mention detection 

##### Clinical NER

The Clinical NER component is initialized from a pretrained Bio_ClinicalBERT model and further fine-tuned on the challenge dataset.

(Optional) Test the data pipeline:

```bash
python research/scripts/mention_detection/clinical_ner/test_data_pipeline.py
```

Finetune the clinical NER model:
```bash
python research/scripts/mention_detection/clinical_ner/train_clinical_ner.py
```
Run inference on the test split:

```bash
python research/scripts/mention_detection/clinical_ner/inference_clinical_ner.py --use_test_split
```
##### GPT-4 fine-tuning and evaluation

Set the OpenAI API key as an environment variable:

```bash
export OPENAI_API_KEY="your_api_key"
```

Prepare the fine-tuning dataset (inline format):
```bash
python research/scripts/mention_detection/finetuning-gpt-4/prepare_finetune_dataset.py \
  --notes research/data/mimic-iv_notes_training_set.csv \
  --annotations research/data/train_annotations.csv \
  --output-dir research/data/finetune_data \
  --format inline 
  ```
To generate the dataset in JSON format, use:
```bash
python research/scripts/mention_detection/finetuning-gpt-4/prepare_finetune_dataset.py \
  --notes research/data/mimic-iv_notes_training_set.csv \
  --annotations research/data/train_annotations.csv \
  --output-dir research/data/finetune_data \
  --format json
```

Run GPT-4 fine-tuning:

For inline format:
```bash
python research/scripts/mention_detection/finetuning-gpt-4/finetune_openai.py run \
  --train research/data/finetune_data/train_inline.jsonl \
  --val research/data/finetune_data/val_inline.jsonl \
  --model gpt-4o-mini-2024-07-18 \
  --n-epochs 3
```
For JSON format:
```bash
python research/scripts/mention_detection/finetuning-gpt-4/finetune_openai.py run \
  --train research/data/finetune_data/train_json.jsonl \
  --val research/data/finetune_data/val_json.jsonl \
  --model gpt-4o-mini-2024-07-18 \
  --n-epochs 3
```

Evaluate the fine-tuned model on the validation set.

Replace <FINE_TUNED_MODEL_ID> with the identifier returned after fine-tuning

For inline format:
```bash
python research/scripts/mention_detection/finetuning-gpt-4/evaluate_finetuned_model.py \
  --model <FINE_TUNED_MODEL_ID> \
  --notes research/data/mimic-iv_notes_training_set.csv \
  --annotations research/data/train_annotations.csv \
  --val-ids research/data/finetune_data/val_note_ids.txt \
  --output research/results/finetuned/val_predictions_inline.csv \
  --chunk-size 500
  ```

  For JSON format:
  ```bash
  python research/scripts/mention_detection/finetuning-gpt-4/evaluate_finetuned_model.py \
  --model <FINE_TUNED_MODEL_ID> \
  --notes research/data/mimic-iv_notes_training_set.csv \
  --annotations research/data/train_annotations.csv \
  --val-ids research/data/finetune_data/val_note_ids.txt \
  --output research/results/finetuned/val_predictions_json.csv \
  --chunk-size 3000 \
  --format json
  ```
##### Clinical NER with entity types
Finetune the typed clinical NER model:

First obtain the SNOMED concept types:
```bash
python research/scripts/mention_detection/clinical_ner_with_type/concept_type-extraction.py
```

Then finetune:
```bash
python research/scripts/mention_detection/clinical_ner_with_type/train_clinical_ner_type.py
```

Run inference on the test split:
```bash
python research/scripts/mention_detection/clinical_ner_with_type/inference_clinical_ner_type.py
```
##### GLiNER
Finetune GLiNER:
```bash
python research/scripts/mention_detection/Gliner/gliner_trainer.py
```
Evaluate using span level matching:
```bash
python research/scripts/mention_detection/Gliner/eval_gliner_spanlevel.py \
  --model_dir research/models/gliner_model_output/final_model \
  --test_json research/data/gliner_data/test.json \
  --entity_types research/data/gliner_data/entity_types.json \
  --threshold 0.5 \
  --device cuda \
  --out_json research/results/gliner_model_output/span_eval_thr_0.5.json

```
Evaluate using nervaluate
```bash
python research/scripts/mention_detection/Gliner/eval_nervaluate_gliner.py \
  --model_dir research/models/gliner_model_output/final_model \
  --test_json research/data/gliner_data/test.json \
  --entity_types research/data/gliner_data/entity_types.json \
  --threshold 0.5 \
  --device cuda

```

---

## Full Entity Linking Pipeline

The full pipeline combines span detection (Stage 1) with SNOMED concept linking (Stage 2):

- **Stage 1:** GLiNER extracts medical entity mentions from text
- **Stage 2:** KRISSBERT + Qdrant links mentions to SNOMED CT concepts

### Quick Start (Model & Collection Already Available)

If you already have the Qdrant collection indexed:

```bash
# Start Qdrant
docker start qdrant

# Run on text (model auto-downloads from HuggingFace)
python research/scripts/run_full_pipeline.py \
  --text "Patient has chest pain and fever" \
  --gliner-model snomedproject/snomed-gliner
```

### Full Setup (Prerequisites)

#### 1. Start Qdrant (Vector Database)

```bash
docker run -d -p 6333:6333 -p 6334:6334 --name qdrant qdrant/qdrant
```

If you already have a Qdrant container:
```bash
docker start qdrant
```

#### 2. GLiNER Model

The fine-tuned GLiNER model is available on HuggingFace and will auto-download:
- `snomedproject/snomed-gliner`

Alternatively, use a locally trained model at `research/models/gliner_model_output2/final_model/`

#### 3. SNOMED CT Data

SNOMED RF2 files are required in `research/data/snomedgraph/` (see "Obtaining Data" section above).

### Setup

Run setup to extract SNOMED terms and index them in Qdrant (required once):

```bash
python research/scripts/run_full_pipeline.py --setup
```

This will:
1. Extract SNOMED terms to `terms.parquet`
2. Index terms with KRISSBERT embeddings into Qdrant

### Usage

#### Text Mode

Extract entities from a string and link to SNOMED concepts:

```bash
python research/scripts/run_full_pipeline.py --text "Patient has chest pain and fever"
```

Using the HuggingFace GLiNER model:
```bash
python research/scripts/run_full_pipeline.py --text "chest pain" --gliner-model snomedproject/snomed-gliner
```

#### Full Pipeline on Test Set

Run both stages on the test dataset:

```bash
python research/scripts/run_full_pipeline.py
```

Custom output path:
```bash
python research/scripts/run_full_pipeline.py --output path/to/output.csv
```

Skip Stage 1 (reuse existing predictions):
```bash
python research/scripts/run_full_pipeline.py --skip-stage1
```

### Options

| Flag | Description |
|------|-------------|
| `--text` | Run in text mode with the given string |
| `--setup` | Set up prerequisites (Qdrant, index) |
| `--topk` | Number of candidate concepts per mention (default: 10) |
| `--mode` | `plain` or `filtered` linking (default: filtered) |
| `--gliner-model` | GLiNER model path or HuggingFace ID |
| `--output` | Output CSV path |



