Analyze this prediction against the gold annotation:

## Mention
- **Text**: "{mention}"
- **Note ID**: {note_id}
- **Position**: characters {start}-{end}
- **Section/Entity Type**: {entity_type}

## Clinical Context
...{left_context} **[{mention}]** {right_context}...

## Gold Annotation (correct answer)
- **Gold Concept ID**: {gold_concept_id}
- **Gold Term**: {gold_term}

## System Prediction
- **Predicted Concept ID**: {predicted_concept_id}
- **Predicted Term**: {predicted_term}
- **Prediction Rank of Gold**: {gold_rank} (1 = correct at top, None = not in candidates)

## All Candidates (from embedding-based linker)

{candidates_text}

---

Analyze this prediction:
1. Is the prediction correct or incorrect?
2. If incorrect, what is the root cause of the error?
3. What reusable policy would help a reranking agent handle this pattern correctly?

Call `submit_insight` with your analysis.
