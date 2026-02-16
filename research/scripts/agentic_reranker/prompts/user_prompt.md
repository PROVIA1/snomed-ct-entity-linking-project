Please analyze this mention and decide the best action (rerank, drop, or modify_span):

## Mention
- **Text**: "{mention}"
- **Note ID**: {note_id}
- **Position**: characters {start}-{end}
- **Section/Entity Type**: {entity_type}

## Clinical Context
...{left_context} **[{mention}]** {right_context}...

## Candidates (from embedding-based linker, current ranking)

{candidates_text}

---

Analyze the candidates using the enrichment data provided above. Consider:
1. Is this mention a real clinical entity, or should it be dropped?
2. Are the span boundaries correct, or do they need modification?
3. Does each candidate's semantic tag match the entity type?
4. Is the specificity level appropriate for the mention?
5. Does the clinical context support or contradict any candidate?
6. Do the parent concepts or defining relationships help disambiguate?
7. Does the mention text match any candidate's synonyms directly?

Call `submit_reranking` with your decision:
- action="rerank" (default): provide ALL {n_candidates} concept IDs ordered best to worst
- action="drop": if this is not a real clinical entity
- action="modify_span": if span boundaries are wrong, provide modified_span + ranked IDs
