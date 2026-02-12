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

// Special value for marking that the correct concept is not in the candidate list
export const NONE_MATCH = '__NONE_MATCH__';

// ============================================================================
// AMBIGUITY SCORE CALCULATION
// ============================================================================
//
// The ambiguity score combines two factors to determine how "urgent" a review is:
//
// 1. CONFIDENCE (50% of score):
//    - How confident is the model in the top candidate?
//    - Low confidence = more urgent
//
// 2. SCORE SIMILARITY (50% of score):
//    - How similar are the top candidates' scores to each other?
//    - If all candidates have similar scores, it's hard to pick the right one
//    - Similar scores = more urgent
//
// Result: ambiguityScore from 0 to 1
//   - 0.0 = Clear winner, high confidence (no review needed)
//   - 1.0 = Low confidence AND all scores similar (urgent review needed)
//
// ============================================================================

export type UrgencyLevel = 'high' | 'medium' | 'low';

export interface Suggestion {
  type: 'ambiguous' | 'low_confidence' | 'close_scores';
  message: string;
  action?: string;
}

/**
 * Calculate the CONFIDENCE component of ambiguity.
 *
 * Maps the top score to an ambiguity contribution:
 * - Score of 1.0 → 0.0 (no ambiguity from confidence)
 * - Score of 0.5 → 0.5 (moderate ambiguity)
 * - Score of 0.0 → 1.0 (max ambiguity from confidence)
 */
function calculateConfidenceAmbiguity(topScore: number): number {
  return 1 - topScore;
}

/**
 * Calculate the SCORE SIMILARITY component of ambiguity.
 *
 * Measures how "spread out" the top-k candidate scores are.
 * If all candidates have similar scores, it's ambiguous.
 *
 * Uses the average gap between the top score and other candidates.
 * - Large gaps (>5%) → 0.0 (clear winner, not ambiguous)
 * - Small gaps (<1%)  → 1.0 (all similar, very ambiguous)
 *
 * Note: Tuned for high-confidence scenarios where scores are typically >90%
 * and gaps between candidates are often just 1-3%.
 */
function calculateSimilarityAmbiguity(candidates: SNOMEDCandidate[]): number {
  // If only one candidate, no similarity ambiguity
  if (candidates.length <= 1) {
    return 0;
  }

  const topScore = candidates[0].score;

  // Look at top 5 candidates max
  const topK = candidates.slice(0, Math.min(5, candidates.length));

  // Calculate average gap between top score and other candidates
  const otherScores = topK.slice(1);
  const gaps = otherScores.map(c => topScore - c.score);
  const averageGap = gaps.reduce((sum, gap) => sum + gap, 0) / gaps.length;

  // Normalize:
  // - Gap of 0.05 (5%) or more = 0.0 similarity ambiguity (clear winner)
  // - Gap of 0.00 = 1.0 similarity ambiguity (all equal)
  // Tuned for typical embedding similarity scores which cluster in the 90s
  const MAX_GAP_FOR_CLARITY = 0.05;
  const normalizedGap = Math.min(averageGap / MAX_GAP_FOR_CLARITY, 1);

  return 1 - normalizedGap;
}

/**
 * Calculate the combined AMBIGUITY SCORE for a set of candidates.
 *
 * Formula: 30% confidence + 70% similarity
 *
 * Weighted toward similarity because in high-confidence scenarios (>90% scores),
 * what matters most is whether there's a clear winner vs. many close alternatives.
 *
 * @returns A score from 0 to 1, where:
 *   - 0.0 = Not ambiguous (confident + clear winner)
 *   - 1.0 = Very ambiguous (low confidence + all similar scores)
 */
export function calculateAmbiguityScore(candidates: SNOMEDCandidate[]): number {
  if (candidates.length === 0) {
    return 1; // No candidates = maximum ambiguity
  }

  const topScore = candidates[0].score;

  // Component 1: Confidence ambiguity (30%)
  const confidenceAmbiguity = calculateConfidenceAmbiguity(topScore);

  // Component 2: Score similarity ambiguity (70%)
  const similarityAmbiguity = calculateSimilarityAmbiguity(candidates);

  // Weight similarity more heavily - in high-confidence scenarios,
  // what matters is whether there's a clear winner
  const CONFIDENCE_WEIGHT = 0.3;
  const SIMILARITY_WEIGHT = 0.7;

  return (CONFIDENCE_WEIGHT * confidenceAmbiguity) + (SIMILARITY_WEIGHT * similarityAmbiguity);
}

/**
 * Convert ambiguity score to an urgency level for display.
 *
 * The ambiguity score reflects how uncertain the top prediction is due to
 * similarly-scored alternatives. High ambiguity = multiple candidates with
 * close scores, making the "winner" less clear.
 *
 * Thresholds (tuned for high-confidence scenarios where most scores are >90%):
 *   - Low urgency:    ambiguity < 0.40 (clear winner, gap of 2%+ to next candidate)
 *   - Medium urgency: ambiguity < 0.65 (some competing candidates worth reviewing)
 *   - High urgency:   ambiguity >= 0.65 (very close scores - needs attention)
 */
export function getUrgencyLevel(candidates: SNOMEDCandidate[]): UrgencyLevel {
  const ambiguity = calculateAmbiguityScore(candidates);

  if (ambiguity < 0.40) return 'low';    // Green - clear winner
  if (ambiguity < 0.65) return 'medium'; // Amber - some competition
  return 'high';                          // Red - very close alternatives
}

/**
 * Legacy function for backward compatibility.
 * Maps urgency to the old confidence level naming.
 */
export type ConfidenceLevel = 'high' | 'medium' | 'low';

export function getConfidenceLevel(score: number): ConfidenceLevel {
  // For single-score queries, just use confidence thresholds
  if (score >= 0.95) return 'high';
  if (score >= 0.88) return 'medium';
  return 'low';
}

/**
 * Check if candidates are ambiguous (for badge display).
 * Uses the high urgency threshold - entities with very close alternatives.
 */
export function isAmbiguous(candidates: SNOMEDCandidate[]): boolean {
  return calculateAmbiguityScore(candidates) >= 0.65;
}

/**
 * Get human-readable suggestions for why an entity needs attention.
 */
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

  // Check for similar scores between candidates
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

  // Check for low confidence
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

// Color mode for entity highlighting
export type ColorMode = 'ambiguity' | 'confidence';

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

// Analysis result (LLMExplanation with optional error)
export interface AnalysisResult extends LLMExplanation {
  error?: string;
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
