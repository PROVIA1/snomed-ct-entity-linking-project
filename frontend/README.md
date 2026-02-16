# SNOMED CT Entity Linking UI

React UI for extracting clinical entities and linking them to SNOMED CT concepts.

![UI Screenshot](ui-screenshot.png)

## Prerequisites

1. **Qdrant** running with indexed SNOMED embeddings
2. **API** running at `localhost:8000`

```bash
# Start Qdrant
docker start qdrant

# Start API (from project root)
cd research/scripts/api
python run_api.py
```

## Quick Start

```bash
npm install
npm run dev
```

Open http://localhost:5173

## Features

- **Entity extraction** - Paste clinical text, extract medical entities with GLiNER
- **SNOMED linking** - Each entity shows ranked SNOMED CT candidates
- **Annotation workflow** - Click entities to review/correct, auto-advances to next
- **Hierarchy viewer** - Click branch icon to explore SNOMED parents/children
- **Export** - Download annotations as JSON

## Keyboard Shortcuts

| Key | Action |
|-----|--------|
| `Tab` | Next entity |
| `↑↓` | Navigate candidates |
| `Enter` | Select candidate |
| `n` | Mark as "not linked" |
| `g` | View hierarchy graph |
| `Esc` | Close popover/panel |

## Configuration

Set API URL via environment variable:

```bash
VITE_API_URL=http://localhost:8000 npm run dev
```

## Build

```bash
npm run build
```

Output in `dist/`.
