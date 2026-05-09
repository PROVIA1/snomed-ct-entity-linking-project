export interface ConceptCandidate {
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
  candidates: ConceptCandidate[];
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

export const NOT_LINKED = '__NOT_LINKED__';
export const NONE_MATCH = '__NONE_MATCH__';

// ---------------------------------------------------------------------------
// Ambiguity scoring
// ---------------------------------------------------------------------------

export type UrgencyLevel = 'high' | 'medium' | 'low';

export interface Suggestion {
  type: 'ambiguous' | 'low_confidence' | 'close_scores';
  message: string;
  action?: string;
}

function calculateConfidenceAmbiguity(topScore: number): number {
  return 1 - topScore;
}

function calculateSimilarityAmbiguity(candidates: ConceptCandidate[]): number {
  if (candidates.length <= 1) return 0;

  const topScore = candidates[0].score;
  const topK = candidates.slice(0, Math.min(5, candidates.length));
  const otherScores = topK.slice(1);
  const gaps = otherScores.map(c => topScore - c.score);
  const averageGap = gaps.reduce((sum, gap) => sum + gap, 0) / gaps.length;

  const MAX_GAP_FOR_CLARITY = 0.05;
  const normalizedGap = Math.min(averageGap / MAX_GAP_FOR_CLARITY, 1);
  return 1 - normalizedGap;
}

export function calculateAmbiguityScore(candidates: ConceptCandidate[]): number {
  if (candidates.length === 0) return 1;

  const topScore = candidates[0].score;
  const confidenceAmbiguity = calculateConfidenceAmbiguity(topScore);
  const similarityAmbiguity = calculateSimilarityAmbiguity(candidates);

  return 0.3 * confidenceAmbiguity + 0.7 * similarityAmbiguity;
}

export function getUrgencyLevel(candidates: ConceptCandidate[]): UrgencyLevel {
  const ambiguity = calculateAmbiguityScore(candidates);
  if (ambiguity < 0.40) return 'low';
  if (ambiguity < 0.65) return 'medium';
  return 'high';
}

export type ConfidenceLevel = 'high' | 'medium' | 'low';

export function getConfidenceLevel(score: number): ConfidenceLevel {
  if (score >= 0.95) return 'high';
  if (score >= 0.88) return 'medium';
  return 'low';
}

export function isAmbiguous(candidates: ConceptCandidate[]): boolean {
  return calculateAmbiguityScore(candidates) >= 0.65;
}

export function getSuggestions(entity: LinkedEntity): Suggestion[] {
  const suggestions: Suggestion[] = [];
  const candidates = entity.candidates;

  if (candidates.length === 0) {
    suggestions.push({
      type: 'low_confidence',
      message: 'No matching concepts found',
      action: 'This mention may not be a medical term',
    });
    return suggestions;
  }

  const topScore = candidates[0].score;

  if (candidates.length >= 2) {
    const gap = candidates[0].score - candidates[1].score;
    if (gap < 0.05) {
      suggestions.push({
        type: 'close_scores',
        message: `Top candidates have nearly equal scores (${(gap * 100).toFixed(1)}% difference)`,
        action: 'Carefully compare the top options',
      });
    } else if (gap < 0.10) {
      suggestions.push({
        type: 'ambiguous',
        message: `Close competition between top candidates (${(gap * 100).toFixed(1)}% gap)`,
        action: 'Review to confirm the best match',
      });
    }
  }

  if (topScore < 0.85) {
    suggestions.push({
      type: 'low_confidence',
      message: `Moderate confidence (${(topScore * 100).toFixed(1)}%)`,
      action: 'Verify this is the correct concept',
    });
  } else if (topScore < 0.70) {
    suggestions.push({
      type: 'low_confidence',
      message: `Low confidence (${(topScore * 100).toFixed(1)}%)`,
      action: 'Consider if a better match exists',
    });
  }

  return suggestions;
}

// ---------------------------------------------------------------------------
// Display & color
// ---------------------------------------------------------------------------

export type ColorMode = 'ambiguity' | 'confidence';

// ---------------------------------------------------------------------------
// Chat / LLM types
// ---------------------------------------------------------------------------

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  timestamp: Date;
}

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

export interface AnalysisResult extends LLMExplanation {
  error?: string;
}

// ---------------------------------------------------------------------------
// Export types
// ---------------------------------------------------------------------------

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

// ---------------------------------------------------------------------------
// Resolver types
// ---------------------------------------------------------------------------

export type ResolverMode = 'snowstorm' | 'custom-backend' | 'llm-only';

export type LLMProviderType = 'openai' | 'azure-openai';

export interface ConceptInfo {
  conceptId: string;
  term: string;
  fsn: string;
}

export interface ConceptRelationship {
  type: string;
  typeId: string;
  target: ConceptInfo;
}

export interface HierarchyResponse {
  concept: ConceptInfo;
  parents: ConceptInfo[];
  children: ConceptInfo[];
  childrenTruncated: boolean;
  relationships: ConceptRelationship[];
}
