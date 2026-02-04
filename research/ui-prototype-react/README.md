# SNOMED CT Entity Linking - React UI

A modern, annotation-focused UI for reviewing and correcting SNOMED CT entity linking predictions.

## Quick Start

```bash
npm install
npm run dev
```

## Key Features

### Optimized for Annotation Workflow

Unlike a typical demo UI, this is designed for efficient annotation:

1. **Inline Popovers** - Click an entity and the candidate list appears right there, no separate panel
2. **Keyboard Navigation** - `Tab` through entities, `↑↓` to navigate candidates, `Enter` to confirm
3. **Auto-advance** - After selecting a concept, automatically moves to the next unreviewed entity
4. **Review Queue** - Entities sorted by confidence (lowest first) so you review uncertain predictions first
5. **Accept All** - Bulk-accept high-confidence predictions with one click
6. **Progress Tracking** - See how many entities you've reviewed at a glance

### Visual Confidence Indicators

- Score bars show confidence at a glance
- Color-coded: green (≥85%), amber (70-84%), red (<70%)
- Low-confidence entities highlighted for review

### Realistic Mock Data

The mock service demonstrates proper behavior of:
- **Top-k**: Limits returned candidates (e.g., top-k=3 shows only 3 best matches)
- **Threshold**: Filters out low-confidence predictions (e.g., threshold=0.7 hides <70%)

## Workflow

1. **Input** - Enter or select example clinical text
2. **Extract** - Click to process and extract entities
3. **Review** - Click entities to see candidates in inline popover
4. **Correct** - Select the correct SNOMED concept (auto-advances to next)
5. **Export** - Download annotations as JSON

## Keyboard Shortcuts

| Key | Action |
|-----|--------|
| `Tab` / `Shift+Tab` | Navigate between entities |
| `↑` / `↓` | Navigate candidates in popover |
| `Enter` | Select highlighted candidate |
| `Escape` | Close popover |

## Project Structure

```
src/
├── components/
│   ├── EntityText.tsx      # Annotated text with inline popovers
│   ├── SettingsBar.tsx     # Top-k, threshold, examples
│   └── ProgressBar.tsx     # Review progress indicator
├── services/
│   └── mockService.ts      # Mock API with realistic data
├── types.ts
├── App.tsx
└── index.css
```

## Connecting to Real API

Replace the mock service:

```typescript
// src/services/api.ts
const API_URL = 'http://localhost:8000';

export async function linkEntities(
  text: string,
  topK: number = 5,
  threshold: number = 0.5
): Promise<EntityLinkingResponse> {
  const response = await fetch(`${API_URL}/link`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text, top_k: topK, threshold }),
  });
  return response.json();
}
```

## Tech Stack

- React 18 + TypeScript
- Vite
- Tailwind CSS
- Lucide React (icons)
