# SNOMED CT Entity Linking UI

React UI for extracting clinical entities and linking them to SNOMED CT concepts.

![UI Screenshot](ui-screenshot.png)

## Prerequisites

- Node.js 18+
- Backend API running at `http://localhost:8000`
- Qdrant running with SNOMED vectors indexed

## Quick Start (from repo root)

1. Start Qdrant:

```bash
make start-qdrant
```

2. Ensure the SNOMED index exists (first run only):

```bash
python3 research/scripts/run_full_pipeline.py --setup --linker-model krissbert
```

3. Start the API in one terminal:

```bash
python3 run_api.py --reload
```

4. Start the UI in another terminal:

```bash
cd frontend
cp .env.example .env.local
npm install
npm run dev
```

Open `http://localhost:5173`.

## Configuration

The UI reads environment values from `frontend/.env.local`.

```bash
VITE_API_URL=http://localhost:8000
VITE_AZURE_OPENAI_ENDPOINT=
VITE_AZURE_OPENAI_API_KEY=
VITE_AZURE_OPENAI_DEPLOYMENT_NAME=
VITE_AZURE_OPENAI_API_VERSION=2024-02-15-preview
```

If your API is on another host/port, set `VITE_API_URL` before running `npm run dev`.

## Features

- Entity extraction from clinical text
- Ranked SNOMED linking candidates per mention
- Annotation workflow with fast keyboard navigation
- SNOMED hierarchy viewer (parents/children/relationships)
- Annotation export

## Keyboard Shortcuts

| Key | Action |
|-----|--------|
| `Tab` | Next entity |
| `↑↓` | Navigate candidates |
| `Enter` | Select candidate |
| `n` | Mark as "not linked" |
| `g` | View hierarchy graph |
| `Esc` | Close popover/panel |

## Build and Preview

```bash
npm run build
npm run preview
```

Build output is written to `frontend/dist`.

## Troubleshooting

- UI loads but extraction fails:
  - Verify API health: `curl http://localhost:8000/health`
- API returns 503:
  - Models may still be loading; retry after startup completes.
  - If it persists, run setup again: `python3 research/scripts/run_full_pipeline.py --setup`
- Hierarchy panel unavailable:
  - Ensure `research/data/snomedgraph/full_concept_graph.gml` exists.
