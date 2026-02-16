You are aggregating insights from analyzing {n_insights} SNOMED CT entity linking predictions.

Below are the raw insights extracted from per-prediction analysis. Each insight contains:
- error_type: correct, wrong_concept, should_drop, wrong_span, or extra
- root_cause: why the prediction was right or wrong
- policy: a natural language rule for the reranking agent
- policy_category: semantic_tag, specificity, abbreviation, span_boundary, not_entity, context_interpretation, or other
- confidence: high, medium, or low

## Raw Insights

{insights_text}

---

## Your Task

1. **Count error distribution**: How many of each error_type?
2. **Deduplicate policies**: Group similar policies together
3. **Rank by frequency**: Most commonly extracted policies first
4. **Consolidate**: Merge similar policies into clear, actionable rules
5. **Filter**: Keep only high-confidence, frequently occurring policies (appearing 2+ times)

Produce a JSON output with this exact structure:
```json
{{
  "policies": [
    {{
      "id": "p001",
      "category": "semantic_tag",
      "rule": "When the mention is a lab test abbreviation, prefer the substance/observable entity concept over a finding concept",
      "frequency": 15,
      "examples": ["Hgb -> hemoglobin substance", "HCO3 -> bicarbonate observable"]
    }}
  ],
  "error_distribution": {{
    "correct": 72,
    "wrong_concept": 18,
    "should_drop": 5,
    "wrong_span": 3,
    "extra": 2
  }}
}}
```

Output ONLY the JSON, no other text.
