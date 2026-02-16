# SNOMED CT Entity Linking API

REST API for extracting clinical entities and linking them to SNOMED CT concepts.

All commands below are run from the repository root.

## Quick Start

1. Create and activate a virtual environment, then install dependencies:

```bash
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

2. Start Qdrant:

```bash
make start-qdrant
```

3. Prepare required indexes/files (first run only):

```bash
python3 research/scripts/run_full_pipeline.py --setup --linker-model krissbert
```

4. Start API server:

```bash
python3 run_api.py --reload
```

Server URL: `http://localhost:8000`

Docs:
- Swagger: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

## Server Options

```bash
python3 run_api.py --port 8080
python3 run_api.py --host 127.0.0.1
python3 run_api.py --reload
```

Direct uvicorn:

```bash
uvicorn research.scripts.api.main:app --host 0.0.0.0 --port 8000 --reload
```

## Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/v1/extract` | POST | Extract entities and return ranked SNOMED candidates |
| `/api/v1/concepts/{concept_id}/hierarchy` | GET | Get SNOMED parents/children/relationships |
| `/health` | GET | Liveness + startup status |
| `/health/ready` | GET | Readiness probe (`503` until fully initialized) |

## Request Examples

### Extract Entities

```bash
curl -X POST http://localhost:8000/api/v1/extract \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Patient presents with chest pain and shortness of breath",
    "top_k": 5
  }'
```

Parameters:

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `text` | string | Yes | - | Clinical text (max 50,000 chars) |
| `top_k` | integer | No | 10 | Candidates per entity (1-100) |

### Get Concept Hierarchy

```bash
curl http://localhost:8000/api/v1/concepts/22298006/hierarchy
```

### Health Checks

```bash
curl http://localhost:8000/health
curl http://localhost:8000/health/ready
```

## Response Shape

### ExtractionResponse

| Field | Type | Description |
|-------|------|-------------|
| `entities` | array | Extracted entities |
| `text` | string | Original input text |
| `processing_time_ms` | float | End-to-end processing time |

### ExtractedEntity

| Field | Type | Description |
|-------|------|-------------|
| `mention` | string | Mention text |
| `type` | string | Entity category |
| `start` | integer | Start character offset |
| `end` | integer | End character offset |
| `candidates` | array | Ranked SNOMED candidates |

### SnomedCandidate

| Field | Type | Description |
|-------|------|-------------|
| `concept_id` | string | SNOMED CT concept ID |
| `score` | float | Similarity score |
| `term` | string | Preferred term |
| `fsn` | string | Fully specified name |
| `semantic_tag` | string or null | Semantic tag |

## Error Codes

| Status | Meaning |
|--------|---------|
| `200` | Success |
| `404` | Concept not found (hierarchy endpoint) |
| `422` | Request validation error |
| `500` | Internal server error |
| `503` | Service not ready or missing prerequisites |

## Troubleshooting

- `/api/v1/extract` returns `503`:
  - Startup may still be loading models; check `curl /health`.
  - If `qdrant_connected=false`, start Qdrant.
  - If models are missing, run setup again with `--setup`.
- Hierarchy endpoint returns `503`:
  - Ensure `research/data/snomedgraph/full_concept_graph.gml` exists.
- Very slow first request:
  - Expected; model and graph loading can take 30-60+ seconds on cold start.
