# SNOMED Entity Linking UI Prototype

A prototype UI for the SNOMED CT entity linking system.

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the Streamlit app
streamlit run app.py
```

## Files

- `app.py` - Streamlit UI application
- `mock_service.py` - Mock service simulating the FastAPI backend

## Mock Service

The mock service (`mock_service.py`) simulates the entity linking API with pre-defined responses for example inputs:

1. "Patient has chest pain and fever"
2. "Patient presents with shortness of breath and swelling in the lower extremities"
3. "Performed laparoscopic cholecystectomy for gallstones"

### API Schema

**Request:**
```json
{
    "text": "Patient has chest pain and fever",
    "top_k": 5,
    "threshold": 0.5
}
```

**Response:**
```json
{
    "text": "Patient has chest pain and fever",
    "entities": [
        {
            "mention": "chest pain",
            "entity_type": "Clinical finding",
            "start": 12,
            "end": 22,
            "candidates": [
                {
                    "concept_id": "29857009",
                    "term": "Chest pain",
                    "fsn": "Chest pain (finding)",
                    "semantic_tag": "finding",
                    "score": 0.9523
                }
            ]
        }
    ],
    "processing_time_ms": 523.4
}
```

## Connecting to Real Service

When the FastAPI service is ready, update `mock_service.py` to make actual HTTP requests:

```python
import httpx

API_URL = "http://localhost:8000/link"

def link_entities(text: str, top_k: int = 5, threshold: float = 0.5):
    response = httpx.post(API_URL, json={
        "text": text,
        "top_k": top_k,
        "threshold": threshold,
    })
    return response.json()
```
