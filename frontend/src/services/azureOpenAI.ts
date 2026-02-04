import { AISettings } from '../contexts/AIContext';
import { LinkedEntity, LLMExplanation, ExplanationVerdict } from '../types';

export interface AnalysisRequest {
  entity: LinkedEntity;
  noteText: string;
  settings: AISettings;
}

export interface AnalysisResult extends LLMExplanation {
  error?: string;
}

const SYSTEM_PROMPT = `You are a clinical terminology expert specializing in SNOMED CT coding. Your task is to analyze a medical mention from a clinical note and evaluate candidate SNOMED CT concepts.

Given:
1. The mention (highlighted medical term from the note)
2. The surrounding clinical context
3. A list of candidate SNOMED CT concepts with their IDs, terms, and confidence scores

Your job is to:
1. Determine if the top-ranked candidate is the correct concept for this mention in context
2. If not, recommend a better candidate from the list
3. Provide clear reasoning for your decision
4. Note any ambiguity or uncertainty

Respond in JSON format with these fields:
{
  "verdict": "confident" | "likely" | "ambiguous" | "uncertain",
  "recommendedConceptId": "string or null if top candidate is correct",
  "reasoning": "2-3 sentence explanation",
  "keyFactors": ["factor1", "factor2"],
  "ambiguityNote": "optional note about ambiguity",
  "alternativeConsiderations": [{"conceptId": "id", "reason": "why this might be relevant"}]
}

Verdicts:
- "confident": High confidence the recommendation is correct
- "likely": Probably correct but some uncertainty
- "ambiguous": Multiple valid interpretations possible
- "uncertain": Insufficient context to determine`;

function buildUserPrompt(entity: LinkedEntity, noteText: string): string {
  // Extract context around the mention
  const contextStart = Math.max(0, entity.start - 200);
  const contextEnd = Math.min(noteText.length, entity.end + 200);
  const context = noteText.slice(contextStart, contextEnd);

  const candidatesText = entity.candidates
    .slice(0, 5)
    .map((c, i) => `${i + 1}. [${c.conceptId}] ${c.term} (${c.semanticTag}) - Score: ${(c.score * 100).toFixed(1)}%`)
    .join('\n');

  return `**Mention:** "${entity.mention}"
**Entity Type:** ${entity.entityType}

**Clinical Context:**
"...${context}..."

**Candidate SNOMED CT Concepts:**
${candidatesText}

Analyze whether the top candidate is correct for this mention in context. If a different candidate is more appropriate, recommend it.`;
}

function parseResponse(responseText: string): LLMExplanation {
  try {
    // Try to extract JSON from the response
    const jsonMatch = responseText.match(/\{[\s\S]*\}/);
    if (!jsonMatch) {
      throw new Error('No JSON found in response');
    }

    const parsed = JSON.parse(jsonMatch[0]);

    return {
      verdict: (parsed.verdict as ExplanationVerdict) || 'uncertain',
      recommendedConceptId: parsed.recommendedConceptId || null,
      reasoning: parsed.reasoning || 'Unable to parse reasoning',
      keyFactors: Array.isArray(parsed.keyFactors) ? parsed.keyFactors : [],
      ambiguityNote: parsed.ambiguityNote,
      alternativeConsiderations: parsed.alternativeConsiderations?.map((a: { conceptId: string; reason: string }) => ({
        conceptId: a.conceptId,
        reason: a.reason,
      })),
    };
  } catch (err) {
    // If JSON parsing fails, create a basic response
    return {
      verdict: 'uncertain',
      recommendedConceptId: null,
      reasoning: responseText.slice(0, 500),
      keyFactors: [],
      ambiguityNote: 'Could not parse structured response',
    };
  }
}

export async function analyzeEntity(request: AnalysisRequest): Promise<AnalysisResult> {
  const { entity, noteText, settings } = request;

  if (!settings.isConfigured) {
    return {
      verdict: 'uncertain',
      recommendedConceptId: null,
      reasoning: 'AI settings not configured',
      keyFactors: [],
      error: 'Please configure Azure OpenAI settings first',
    };
  }

  const url = `${settings.endpoint}/openai/deployments/${settings.deploymentName}/chat/completions?api-version=${settings.apiVersion}`;

  try {
    const response = await fetch(url, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'api-key': settings.apiKey,
      },
      body: JSON.stringify({
        messages: [
          { role: 'system', content: SYSTEM_PROMPT },
          { role: 'user', content: buildUserPrompt(entity, noteText) },
        ],
        temperature: 0.3,
        max_tokens: 1000,
        response_format: { type: 'json_object' },
      }),
    });

    if (!response.ok) {
      const errorText = await response.text();
      throw new Error(`API error ${response.status}: ${errorText}`);
    }

    const data = await response.json();
    const content = data.choices?.[0]?.message?.content;

    if (!content) {
      throw new Error('Empty response from API');
    }

    return parseResponse(content);
  } catch (err) {
    const errorMessage = err instanceof Error ? err.message : 'Unknown error';
    return {
      verdict: 'uncertain',
      recommendedConceptId: null,
      reasoning: 'Failed to get AI analysis',
      keyFactors: [],
      error: errorMessage,
    };
  }
}
