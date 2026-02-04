export interface SNOMEDCandidate {
  conceptId: string;
  term: string;
  fsn: string;
  semanticTag: string;
  score: number;
}

export interface LinkedEntity {
  mention: string;
  entityType: EntityType;
  start: number;
  end: number;
  candidates: SNOMEDCandidate[];
}

export interface EntityLinkingResponse {
  text: string;
  entities: LinkedEntity[];
  processingTimeMs: number;
}

export type EntityType = string;

export interface Annotation {
  entityKey: string;
  selectedConceptId: string;
}

// Special value for marking a mention as not linked to any SNOMED concept
export const NOT_LINKED = '__NOT_LINKED__';

// Confidence levels for ambiguity detection
export type ConfidenceLevel = 'high' | 'medium' | 'low';

// Suggestion types for entities that need attention
export interface Suggestion {
  type: 'ambiguous' | 'low_confidence' | 'close_scores';
  message: string;
  action?: string;
}

// Get confidence level based on top score
// Thresholds tuned for scores typically in the 90s range
export function getConfidenceLevel(score: number): ConfidenceLevel {
  if (score >= 0.95) return 'high';
  if (score >= 0.88) return 'medium';
  return 'low';
}

// Check if entity is ambiguous (close scores between top candidates)
export function isAmbiguous(candidates: SNOMEDCandidate[]): boolean {
  if (candidates.length < 2) return false;
  const scoreGap = candidates[0].score - candidates[1].score;
  return scoreGap < 0.1; // Less than 10% gap between top 2
}

// Get suggestions for an entity
export function getSuggestions(entity: LinkedEntity): Suggestion[] {
  const suggestions: Suggestion[] = [];
  const topScore = entity.candidates[0]?.score ?? 0;

  if (entity.candidates.length >= 2) {
    const scoreGap = entity.candidates[0].score - entity.candidates[1].score;
    if (scoreGap < 0.1) {
      suggestions.push({
        type: 'ambiguous',
        message: `Top 2 candidates have similar scores (${(scoreGap * 100).toFixed(0)}% gap)`,
        action: 'Review candidates to select the correct concept',
      });
    }
  }

  if (topScore < 0.70) {
    suggestions.push({
      type: 'low_confidence',
      message: `Low linking confidence (${(topScore * 100).toFixed(0)}%)`,
      action: 'Consider if this mention needs a different concept',
    });
  }

  return suggestions;
}

// Chat message for AI assistant
export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  timestamp: Date;
}

// LLM explanation verdict
export type ExplanationVerdict = 'confident' | 'likely' | 'ambiguous' | 'uncertain';

export interface LLMExplanation {
  verdict: ExplanationVerdict;
  recommendedConceptId: string | null;
  reasoning: string;
  keyFactors: string[];
  ambiguityNote?: string;
  alternativeConsiderations?: Array<{
    conceptId: string;
    reason: string;
  }>;
}

// Export types
export type AnnotationStatus = 'confirmed' | 'auto-accepted' | 'skipped' | 'pending';

export interface ExportedAnnotation {
  noteId: string;
  exportedAt: string;
  originalText: string;
  annotations: Array<{
    mention: string;
    start: number;
    end: number;
    entityType: string;
    conceptId: string | null;
    conceptTerm: string | null;
    semanticTag?: string;
    confidence: number;
    status: AnnotationStatus;
    wasAmbiguous: boolean;
    notLinked: boolean;
  }>;
  summary: {
    totalEntities: number;
    confirmed: number;
    autoAccepted: number;
    notLinked: number;
    pending: number;
  };
}
