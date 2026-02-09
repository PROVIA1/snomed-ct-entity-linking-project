# SNOMED CT Entity Linking API

A REST API service for extracting clinical entities from text and linking them to SNOMED CT concepts.

## Prerequisites

1. **Qdrant** must be running with the SNOMED index loaded
2. **Python dependencies** installed

```bash
# Install dependencies
uv pip install -r requirements.txt

# Ensure Qdrant is running
docker run -d -p 6333:6333 -p 6334:6334 qdrant/qdrant

# Ensure you can run the pipeline in isolation
python run_full_pipeline.py --text "chest pain" --gliner-model snomedproject/snomed-gliner

```

## Running the Server

### Basic Usage

```bash
python run_api.py
```

Server starts at `http://localhost:8000`

### Swagger Docs

View Swagger docs: Open http://localhost:8000/docs in your browser

### Options

```bash
python run_api.py --port 8080        # Custom port
python run_api.py --host 127.0.0.1   # Localhost only
python run_api.py --reload           # Auto-reload for development
```

### Using uvicorn directly

```bash
uvicorn research.scripts.api.main:app --host 0.0.0.0 --port 8000
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/v1/extract` | POST | Extract entities and link to SNOMED |
| `/health` | GET | Basic health check |
| `/health/ready` | GET | Readiness probe (503 if not ready) |
| `/docs` | GET | Swagger UI documentation |
| `/redoc` | GET | ReDoc documentation |

## Making Requests

### Extract Entities

**Request:**

```bash
curl -X POST http://localhost:8000/api/v1/extract \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Patient presents with chest pain and shortness of breath",
    "top_k": 5
  }'
```

**Parameters:**

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `text` | string | Yes | - | Clinical text to analyze (max 50,000 chars) |
| `top_k` | integer | No | 10 | Number of SNOMED candidates per entity (1-100) |

**Response:**

```json
{
  "entities": [
    {
      "mention": "chest pain",
      "type": "Clinical finding",
      "start": 22,
      "end": 32,
      "candidates": [
        {
          "concept_id": "29857009",
          "score": 0.9234,
          "term": "Chest pain",
          "fsn": "Chest pain (finding)",
          "semantic_tag": "finding"
        },
        {
          "concept_id": "426396005",
          "score": 0.8912,
          "term": "Cardiac chest pain",
          "fsn": "Cardiac chest pain (finding)",
          "semantic_tag": "finding"
        }
      ]
    },
    {
      "mention": "shortness of breath",
      "type": "Clinical finding",
      "start": 37,
      "end": 56,
      "candidates": [
        {
          "concept_id": "267036007",
          "score": 0.9156,
          "term": "Dyspnea",
          "fsn": "Dyspnea (finding)",
          "semantic_tag": "finding"
        }
      ]
    }
  ],
  "text": "Patient presents with chest pain and shortness of breath",
  "processing_time_ms": 245.7
}
```

### Health Check

```bash
curl http://localhost:8000/health
```

**Response:**

```json
{
  "status": "healthy",
  "qdrant_connected": true,
  "models_loaded": true,
  "version": "1.0.0"
}
```

### Readiness Check

```bash
curl http://localhost:8000/health/ready
```

Returns `200 OK` when ready, `503 Service Unavailable` during startup.

## Python Client Example

```python
import requests

def extract_entities(text: str, top_k: int = 10) -> dict:
    response = requests.post(
        "http://localhost:8000/api/v1/extract",
        json={"text": text, "top_k": top_k}
    )
    response.raise_for_status()
    return response.json()

# Example usage
result = extract_entities("Patient has diabetes and hypertension")

for entity in result["entities"]:
    print(f"\nEntity: {entity['mention']} ({entity['type']})")
    print(f"  Position: {entity['start']}-{entity['end']}")
    print(f"  Top candidate: {entity['candidates'][0]['fsn']}")
    print(f"  SNOMED ID: {entity['candidates'][0]['concept_id']}")
    print(f"  Score: {entity['candidates'][0]['score']:.4f}")
```

## JavaScript/Fetch Example

```javascript
async function extractEntities(text, topK = 10) {
  const response = await fetch('http://localhost:8000/api/v1/extract', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({ text, top_k: topK }),
  });

  if (!response.ok) {
    throw new Error(`HTTP error! status: ${response.status}`);
  }

  return response.json();
}

// Example usage
extractEntities('Patient has chest pain and fever')
  .then(result => {
    console.log(`Found ${result.entities.length} entities`);
    result.entities.forEach(entity => {
      console.log(`- ${entity.mention}: ${entity.candidates[0]?.concept_id}`);
    });
  });
```

## Response Schema

### ExtractionResponse

| Field | Type | Description |
|-------|------|-------------|
| `entities` | array | List of extracted entities |
| `text` | string | Original input text |
| `processing_time_ms` | float | Processing time in milliseconds |

### ExtractedEntity

| Field | Type | Description |
|-------|------|-------------|
| `mention` | string | The text span that was extracted |
| `type` | string | Entity type (e.g., "Clinical finding", "Body structure") |
| `start` | integer | Start character offset in the text |
| `end` | integer | End character offset in the text |
| `candidates` | array | Ranked list of SNOMED candidates |

### SnomedCandidate

| Field | Type | Description |
|-------|------|-------------|
| `concept_id` | string | SNOMED CT concept ID |
| `score` | float | Similarity score (0-1) |
| `term` | string | Preferred term |
| `fsn` | string | Fully Specified Name |
| `semantic_tag` | string | Semantic tag (e.g., "finding", "procedure") |

## Error Handling

| Status Code | Description |
|-------------|-------------|
| `200` | Success |
| `422` | Validation error (invalid request body) |
| `500` | Internal server error |
| `503` | Service unavailable (models not loaded) |

## Notes

- The first request after startup may be slow (~30-60 seconds) as models are loaded into memory
- Subsequent requests are fast (typically 100-500ms depending on text length)
- CORS is enabled for cross-origin requests from browser applications
