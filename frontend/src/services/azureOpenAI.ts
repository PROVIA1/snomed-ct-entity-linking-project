import { AISettings } from '../contexts/AIContext';
import { LinkedEntity, LLMExplanation, ExplanationVerdict, ChatMessage } from '../types';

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
2. If not, recommend a better candidate from the list OR indicate special cases:
   - If NONE of the candidates are appropriate, set recommendedConceptId to "__NONE_MATCH__"
   - If this mention is NOT a medical/SNOMED concept (e.g., a name, location, or non-clinical term), set recommendedConceptId to "__NOT_LINKED__"
3. Provide clear reasoning for your decision
4. Note any ambiguity or uncertainty

Respond in JSON format with these fields:
{
  "verdict": "confident" | "likely" | "ambiguous" | "uncertain",
  "recommendedConceptId": "conceptId | null (top candidate is correct) | __NOT_LINKED__ | __NONE_MATCH__",
  "reasoning": "2-3 sentence explanation",
  "keyFactors": ["factor1", "factor2"],
  "ambiguityNote": "optional note about ambiguity",
  "alternativeConsiderations": [{"conceptId": "id", "reason": "why this might be relevant"}]
}

Special values for recommendedConceptId:
- null: The top-ranked candidate is correct
- "__NOT_LINKED__": This mention is not a medical/SNOMED concept
- "__NONE_MATCH__": None of the candidates are correct, but a different SNOMED concept may exist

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

// ============================================================================
// CHAT FUNCTIONALITY
// ============================================================================

const CHAT_SYSTEM_PROMPT = `You are a clinical terminology assistant helping with SNOMED CT entity linking. You have access to a clinical note and the extracted medical entities with their candidate SNOMED CT concepts.

Your role is to:
1. Answer questions about the clinical note
2. Help clarify ambiguous entity mappings
3. Provide guidance on SNOMED CT concept selection
4. Summarize the note or specific sections

Be concise and helpful. When referring to specific entities or concepts, be specific about which ones you mean.`;

export interface ChatRequest {
  message: string;
  noteText: string;
  entities: LinkedEntity[];
  annotations: Record<string, string>;
  conversationHistory: ChatMessage[];
  settings: AISettings;
}

export interface ChatResponse {
  message: string;
  error?: string;
}

function buildChatContext(noteText: string, entities: LinkedEntity[], annotations: Record<string, string>): string {
  const entitiesSummary = entities.map(e => {
    const key = `${e.start}_${e.end}_${e.mention}`;
    const annotation = annotations[key];
    const status = annotation ? (annotation === '__NOT_LINKED__' ? 'marked as not linked' : `selected: ${annotation}`) : 'pending review';
    const topCandidates = e.candidates.slice(0, 3).map(c => `${c.term} (${c.conceptId}, ${(c.score * 100).toFixed(0)}%)`).join(', ');
    return `- "${e.mention}" [${e.entityType}]: ${status}. Candidates: ${topCandidates}`;
  }).join('\n');

  return `**Clinical Note:**
${noteText}

**Extracted Entities (${entities.length} total):**
${entitiesSummary}`;
}

export async function sendChatMessage(request: ChatRequest): Promise<ChatResponse> {
  const { message, noteText, entities, annotations, conversationHistory, settings } = request;

  if (!settings.isConfigured) {
    return {
      message: '',
      error: 'Please configure Azure OpenAI settings first',
    };
  }

  const url = `${settings.endpoint}/openai/deployments/${settings.deploymentName}/chat/completions?api-version=${settings.apiVersion}`;

  // Build messages array
  const messages = [
    { role: 'system', content: CHAT_SYSTEM_PROMPT },
    { role: 'user', content: `Here is the context for our conversation:\n\n${buildChatContext(noteText, entities, annotations)}` },
    { role: 'assistant', content: 'I understand. I have the clinical note and the extracted entities with their SNOMED CT candidates. How can I help you?' },
    ...conversationHistory.map(m => ({ role: m.role, content: m.content })),
    { role: 'user', content: message },
  ];

  try {
    const response = await fetch(url, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'api-key': settings.apiKey,
      },
      body: JSON.stringify({
        messages,
        temperature: 0.7,
        max_tokens: 800,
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

    return { message: content };
  } catch (err) {
    const errorMessage = err instanceof Error ? err.message : 'Unknown error';
    return {
      message: '',
      error: errorMessage,
    };
  }
}
