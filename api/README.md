# SNOMED-CT Entity Linking API

REST API for extracting medical entities from clinical text and linking them to SNOMED-CT concepts.

## Overview

This API provides endpoints for:

- **Full extraction pipeline** - Detect mentions and link to SNOMED-CT in one call
- **Mention detection** - NER-only endpoint for identifying medical entities
- **Concept linking** - Link pre-identified mentions to SNOMED-CT concepts
- **Concept lookup** - Get details about specific SNOMED-CT concepts

## Quick Start

### Prerequisites

- Python 3.13+
- [uv](https://docs.astral.sh/uv/) package manager
- Qdrant running locally (for concept linking)
- Trained models (see main project README)

### Installation

```bash
cd api
uv sync
```

### Running the API

```bash
# Development mode (with auto-reload)
uv run uvicorn snomed_ct_linker_api.main:app --reload

# Or use the script command
uv run serve
```

The API will be available at `http://localhost:8000`.

### API Documentation

Once running, visit:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`
- OpenAPI JSON: `http://localhost:8000/openapi.json`

## Endpoints

### `POST /api/v1/extract`

Full pipeline: detect mentions and link to SNOMED-CT concepts.

```bash
curl -X POST "http://localhost:8000/api/v1/extract" \
  -H "Content-Type: application/json" \
  -d '{"text": "Patient presents with chest pain and shortness of breath."}'
```

### `POST /api/v1/mentions`

Detect medical mentions only (no linking).

```bash
curl -X POST "http://localhost:8000/api/v1/mentions" \
  -H "Content-Type: application/json" \
  -d '{"text": "Patient has diabetes mellitus type 2."}'
```

### `POST /api/v1/link`

Link pre-identified mentions to SNOMED-CT concepts.

```bash
curl -X POST "http://localhost:8000/api/v1/link" \
  -H "Content-Type: application/json" \
  -d '{"mentions": [{"text": "chest pain"}, {"text": "dyspnea"}]}'
```

### `GET /api/v1/concepts/{concept_id}`

Look up details for a SNOMED-CT concept.

```bash
curl "http://localhost:8000/api/v1/concepts/29857009"
```

### `GET /api/v1/health`

Health check endpoint.

```bash
curl "http://localhost:8000/api/v1/health"
```

## Configuration

Configuration is via environment variables or a `.env` file in the `api/` directory.

| Variable | Default | Description |
|----------|---------|-------------|
| `DEBUG` | `false` | Enable debug mode with auto-reload |
| `NER_MODEL_PATH` | `../research/models/...` | Path to NER model checkpoint |
| `NER_CONFIG_PATH` | `../research/models/...` | Path to NER config JSON |
| `SAPBERT_MODEL` | `cambridgeltl/SapBERT-from-PubMedBERT-fulltext` | HuggingFace model ID |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant server URL |
| `QDRANT_API_KEY` | - | Qdrant API key (if required) |
| `QDRANT_COLLECTION` | `snomed_terms_sapbert` | Qdrant collection name |
| `MAX_WORKERS` | `4` | Thread pool size for model inference |

## Development

### Running Tests

```bash
uv run pytest
```

### Project Structure

```
api/
├── pyproject.toml              # Project config and dependencies
├── README.md                   # This file
├── src/
│   └── snomed_ct_linker_api/
│       ├── __init__.py
│       ├── main.py             # FastAPI app entry point
│       ├── config.py           # Settings
│       ├── models/             # Pydantic request/response schemas
│       │   ├── requests.py
│       │   └── responses.py
│       ├── routers/            # API endpoints
│       │   ├── extract.py
│       │   ├── mentions.py
│       │   ├── link.py
│       │   ├── concepts.py
│       │   └── health.py
│       └── services/           # Business logic
│           ├── mention_detector.py
│           ├── concept_linker.py
│           └── snomed_service.py
└── tests/
```

## License

See the main project repository for license information.
