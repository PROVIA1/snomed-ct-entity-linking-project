# Agentic Reranker Design Notes

## Key Design Decision: Tool-Free Enriched Prompt

**Date**: 2026-02-16

### Problem

The initial reranker design gave the LLM agent access to 14+ external tools
(SNOMED lookups, context tools, web search). This caused:

1. **5-7 tool calls per mention** -> ~10s per mention with Anthropic API
2. **Rate limit issues** at scale (450k input tokens/min limit)
3. **Dependency on local SNOMED data** (RF2 files, Qdrant vector store)
4. **Multiple API round-trips** per mention (6+ turns average)

### Solution

The Stage 2 enriched CSV (`merged_dict_gatortron_krissbert_linked_enriched.csv`)
already contains ALL candidate data needed for reranking:

| CSV Column | Data | Delimiter |
|---|---|---|
| `candidate_fsns` | Fully Specified Names | `\|` between candidates |
| `candidate_synonyms` | Alternative terms | `\|` between candidates, `;;` within |
| `candidate_definitions` | Text definitions | `\|` between candidates |
| `candidate_parents` | Parent concepts | `\|` between candidates, `;;` within, `concept_id:term` format |
| `candidate_relationships` | Defining relationships | `\|` between candidates, `;;` within |
| `candidate_semantic_tags` | Semantic tags | `\|` between candidates |

All this data is now embedded directly in the user prompt. The agent has
**one tool: `submit_reranking`**. It analyzes the enriched candidates and
submits its reranking in a single turn.

### Benefits

- **1 API call per mention** instead of 5-7
- **~2-3s per mention** instead of ~10s
- **No local SNOMED data dependency**
- **No rate limit issues** (much lower token throughput)
- **Simpler code** (no tool handler complexity)

### What Gets Embedded in the Prompt

For each candidate (up to top_k=5), the prompt includes:
- Fully Specified Name with semantic tag
- Embedding similarity score
- Synonyms (up to 10)
- Text definition (truncated at 300 chars)
- Parent concepts (up to 5)
- Defining relationships (up to 8)

Plus clinical context: surrounding text, note section/entity type.

### Validation

The agent validates inputs strictly and provides clear error messages:
- Missing `concept_id` or `fsn` on any candidate -> ValueError with column name
- Missing `note_text` -> ValueError explaining context requirement
- Missing enrichment columns -> WARNING (not error) with accuracy note
- Empty candidates -> ValueError

### Files

- `tools.py` - Single `submit_reranking` tool, no external dependencies
- `agent.py` - `format_enriched_candidates()` renders all data inline
- `e2e_test.py` - `load_sample()` parses all enrichment columns from CSV
- `run_reranking.py` - `load_enriched_mentions()` with full validation
- `config.py` - `RerankerConfig` dataclass
- `guidelines.py` - Loads annotation guidelines into system prompt

### CSV Format Reference

```
concept_candidates: 387713003|44148007|232717009
candidate_scores: 0.983711|0.973672|0.973246
candidate_semantic_tags: procedure|procedure|procedure
candidate_fsns: Surgical procedure (procedure)|Revision of enterostomy (procedure)|...
candidate_synonyms: Surgical procedure;;Operation;;Surgery|Revision of enterostomy;;...
candidate_definitions: Intentional, structural alteration...||| (often empty)
candidate_parents: 71388002:Procedure|120173009:Abdomen repair;;87150006:Enterostomy|...
candidate_relationships: |246513007:Revision - value;;Direct morphology:Intestinal stoma|...
```

### Scale Estimates

The enriched Stage 2 CSV has **24,555 unique mentions** across 68 notes.
(The 9.1M `wc -l` count includes lines within multi-line `note_text` fields.)

With the tool-free design (1 API call per mention, ~3s/mention at concurrency=5):
- **concurrency=5**: ~20h, ~$479 (Sonnet pricing)
- **concurrency=10**: ~10h, ~$479
- **concurrency=20**: ~5h, ~$479

Previous tool-heavy design would have been 5-7x slower and triggered rate limits.

### Gold Data Isolation

The gold `concept_id` from the evaluation annotations is NEVER passed to the
reranker. The agent only sees:
- The mention text and its position
- The clinical context (note text)
- The candidate list from the embedding model
- Enrichment data for each candidate

This was verified by audit on 2026-02-16.
