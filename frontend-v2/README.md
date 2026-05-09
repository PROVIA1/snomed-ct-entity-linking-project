# SNOMED CT Annotator

A standalone, browser-based UI for annotating clinical text with SNOMED CT concepts. Designed for **pre-annotation workflows** where humans review and correct machine suggestions.

No heavy infrastructure required. The default mode uses an LLM for entity extraction and the free public [Snowstorm](https://browser.ihtsdotools.org/) terminology server for concept lookup, so you only need an OpenAI (or Azure OpenAI) API key to get started.

## Quick start

```bash
npm install
cp .env.example .env.local   # add your OpenAI key here, or configure in the UI
npm run dev                   # http://localhost:5173
```

On first launch, a setup wizard lets you pick a mode and enter credentials.
You can also pre-fill `.env.local` to skip the wizard:

```env
VITE_OPENAI_API_KEY=sk-...
VITE_OPENAI_MODEL=gpt-4o-mini        # or gpt-4o, gpt-4-turbo
```

## Resolver modes

The app has three interchangeable backends, selected at setup:

| Mode | Entity extraction | Concept grounding | Hierarchy | What you need |
|---|---|---|---|---|
| **LLM + Snowstorm** (default) | LLM call | Snowstorm public API | Yes | API key |
| **Custom Backend** | Your backend | Your backend | Your backend | Backend URL |
| **LLM Only** | LLM call | LLM guesses codes | No | API key |

The resolver interface (`src/resolvers/types.ts`) makes it straightforward to add new backends.

## AI components and prompts

All LLM interactions are isolated in `src/services/llm/`. This is the single place to look when tuning AI behavior:

```
src/services/llm/
  types.ts      # all prompts, prompt builders, response parsers
  openai.ts     # OpenAI provider (transport only, no prompt text)
  azure.ts      # Azure OpenAI provider (transport only, no prompt text)
```

**Every prompt** lives as a named export in `src/services/llm/types.ts`:

| Constant | Purpose |
|---|---|
| `EXTRACTION_SYSTEM_PROMPT` | Instructs the LLM to extract medical entity spans from clinical text |
| `EXTRACTION_WITH_CODES_PROMPT` | Same, but also asks for suggested SNOMED CT concept IDs |
| `ANALYSIS_SYSTEM_PROMPT` | Evaluates candidate concepts for a single entity in context |
| `CHAT_SYSTEM_PROMPT` | System message for the interactive chat assistant |
| `CHAT_CONTEXT_PREFIX` | Prefix injected before clinical context in chat |
| `CHAT_PRIMING_MESSAGE` | Assistant's opening message to seed the conversation |
| `TEST_SYSTEM_PROMPT` / `TEST_USER_PROMPT` | Minimal prompts for connection testing |

Prompt builder functions in the same file construct the dynamic user messages:
- `buildAnalysisPrompt()` -- assembles the mention, context window, and candidate list
- `buildChatContext()` -- assembles the full note and entity summary for chat

The provider files (`openai.ts`, `azure.ts`) contain only transport logic -- API calls, headers, error handling. They import prompts from `types.ts` and never define their own.

### AI-powered UI features

These components make LLM calls and can be removed or replaced independently:

| Component | What it does | LLM calls |
|---|---|---|
| `ChatPanel.tsx` | Conversational assistant about the clinical note | `provider.chat()` |
| `LLMExplanation.tsx` | Per-entity analysis with verdict badges and recommendations | `provider.analyzeEntity()` |
| `ProviderSettings.tsx` | Modal to configure API keys and test the connection | `provider.testConnection()` |
| `LLMContext.tsx` | React context that manages provider instances, analysis cache, and batch analysis | -- |

Entity extraction (the "Extract Entities" button) goes through the resolver layer, which calls `provider.extractEntities()` or `provider.extractEntitiesWithCodes()` depending on mode.

## Project structure

```
src/
  App.tsx                          # main shell, resolver instantiation, annotation state
  config.ts                        # localStorage persistence for settings
  types.ts                         # shared types, scoring functions
  components/
    SetupWizard.tsx                # first-run mode/provider configuration
    EntityText.tsx                 # highlighted clinical text with entities
    MentionPanel.tsx               # right-side panel: candidates, keyboard nav, hierarchy
    SuggestionsPanel.tsx           # "needs attention" urgency list
    ChatPanel.tsx                  # AI chat (LLM)
    LLMExplanation.tsx             # per-entity AI analysis (LLM)
    ProviderSettings.tsx           # API key configuration modal (LLM)
    EmbeddedGraph.tsx              # SVG hierarchy graph
    ConceptHierarchyView.tsx       # list-based hierarchy view
    SettingsBar.tsx                # top-k, threshold, example selector
    ProgressBar.tsx                # review progress indicator
  contexts/
    LLMContext.tsx                  # provider state, analysis cache, batch ops
  resolvers/
    types.ts                       # EntityResolver interface
    snowstormResolver.ts           # LLM extraction -> Snowstorm concept search
    customBackendResolver.ts       # proxies to a FastAPI-compatible backend
    llmOnlyResolver.ts             # LLM extracts + guesses SNOMED codes
  services/
    snowstorm.ts                   # Snowstorm REST client (throttled, with retry)
    examples.ts                    # example clinical texts
    llm/
      types.ts                     # ** all prompts and prompt builders **
      openai.ts                    # OpenAI provider (transport only)
      azure.ts                     # Azure OpenAI provider (transport only)
  utils/
    export.ts                      # JSON export of annotations
```

## Stack

React 18, TypeScript, Vite, Tailwind CSS. No backend required. LLM calls go directly from the browser to OpenAI/Azure.

## Keyboard shortcuts (in review panel)

| Key | Action |
|---|---|
| `↑` / `↓` or `j` / `k` | Navigate candidates |
| `Enter` | Select highlighted candidate |
| `1`-`5` | Quick-select candidate by rank |
| `h` | View hierarchy for highlighted candidate |
| `n` | Mark as "not a medical concept" |
| `Tab` / `Shift+Tab` | Next / previous entity |
| `Esc` | Close panel or exit hierarchy |

## Export format

The export button produces a JSON file with all annotations:

```json
{
  "noteId": "note-...",
  "exportedAt": "2026-...",
  "originalText": "...",
  "annotations": [
    {
      "mention": "chest pain",
      "start": 24,
      "end": 34,
      "entityType": "finding",
      "conceptId": "29857009",
      "conceptTerm": "Chest pain",
      "semanticTag": "finding",
      "confidence": 0.97,
      "status": "confirmed",
      "wasAmbiguous": false,
      "notLinked": false
    }
  ],
  "summary": {
    "totalEntities": 12,
    "confirmed": 10,
    "autoAccepted": 1,
    "notLinked": 1,
    "pending": 0
  }
}
```

## Environment variables

All optional. The setup wizard can configure everything at runtime.

| Variable | Default | Purpose |
|---|---|---|
| `VITE_OPENAI_API_KEY` | -- | OpenAI API key |
| `VITE_OPENAI_MODEL` | `gpt-4o-mini` | OpenAI model |
| `VITE_AZURE_OPENAI_ENDPOINT` | -- | Azure endpoint URL |
| `VITE_AZURE_OPENAI_API_KEY` | -- | Azure API key |
| `VITE_AZURE_OPENAI_DEPLOYMENT_NAME` | -- | Azure deployment |
| `VITE_AZURE_OPENAI_API_VERSION` | `2024-02-15-preview` | Azure API version |
| `VITE_API_URL` | `http://localhost:8000` | Custom backend URL |
| `VITE_SNOWSTORM_URL` | `https://browser.ihtsdotools.org/snowstorm/snomed-ct` | Snowstorm server |

## Custom backend integration

In "Custom Backend" mode, the app expects these endpoints:

- `POST /api/v1/extract` -- entity extraction (body: `{ text, top_k, threshold }`)
- `GET /api/v1/concepts/{id}/hierarchy` -- concept hierarchy
- `GET /api/v1/health` -- health check

Response format uses snake_case (`concept_id`, `semantic_tag`); the resolver handles conversion. See `src/resolvers/customBackendResolver.ts` for the full mapping.
