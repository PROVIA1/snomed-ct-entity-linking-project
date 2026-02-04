import type { Entity, AmbiguityInfo, Suggestion, ConfidenceLevel, Candidate } from '../types';

// Thresholds for ambiguity detection
const SCORE_GAP_THRESHOLD = 0.05;
const LOW_CONFIDENCE_THRESHOLD = 0.7;
const MEDIUM_CONFIDENCE_THRESHOLD = 0.85;
const VAGUE_TERMS = new Set([
  'pain', 'problem', 'issue', 'symptoms', 'complaint', 'condition',
  'disease', 'disorder', 'abnormality', 'lesion', 'mass', 'growth'
]);

export function calculateConfidenceLevel(score: number): ConfidenceLevel {
  if (score >= MEDIUM_CONFIDENCE_THRESHOLD) return 'high';
  if (score >= LOW_CONFIDENCE_THRESHOLD) return 'medium';
  return 'low';
}

export function detectAmbiguity(
  mention: string,
  candidates: Candidate[],
  entityType: string,
  _section?: string  // Reserved for future section-aware disambiguation
): AmbiguityInfo {
  const reasons: string[] = [];
  let isAmbiguous = false;

  if (candidates.length < 2) {
    return {
      isAmbiguous: false,
      scoreGap: 1.0,
      confidence: candidates.length > 0 ? calculateConfidenceLevel(candidates[0].score) : 'low',
      reasons: []
    };
  }

  const topScore = candidates[0].score;
  const secondScore = candidates[1].score;
  const scoreGap = topScore - secondScore;

  // Check for close scores (ambiguous candidates)
  if (scoreGap < SCORE_GAP_THRESHOLD) {
    isAmbiguous = true;
    reasons.push(`Top candidates have similar scores (gap: ${(scoreGap * 100).toFixed(1)}%)`);
  }

  // Check for low confidence
  if (topScore < LOW_CONFIDENCE_THRESHOLD) {
    isAmbiguous = true;
    reasons.push(`Low linking confidence (${(topScore * 100).toFixed(1)}%)`);
  }

  // Check for semantic type mismatch
  const topTag = candidates[0].semanticTag?.toLowerCase();
  if (topTag && entityType && !topTag.includes(entityType.toLowerCase())) {
    reasons.push(`Entity type "${entityType}" may not match semantic tag "${topTag}"`);
  }

  // Check for vague mention
  const mentionLower = mention.toLowerCase().trim();
  if (VAGUE_TERMS.has(mentionLower)) {
    reasons.push(`"${mention}" is a vague term - consider being more specific`);
  }

  return {
    isAmbiguous,
    scoreGap,
    confidence: calculateConfidenceLevel(topScore),
    reasons
  };
}

export function generateSuggestions(entity: Entity): Suggestion[] {
  const suggestions: Suggestion[] = [];
  const { mention, linking, ambiguity, section } = entity;

  // Ambiguity suggestion
  if (ambiguity.isAmbiguous && linking.candidates.length >= 2) {
    const [first, second] = linking.candidates;
    suggestions.push({
      type: 'ambiguous',
      message: `"${mention}" could be "${first.term}" or "${second.term}"`,
      action: 'Select the correct concept or use more specific wording'
    });
  }

  // Vague term suggestion
  const mentionLower = mention.toLowerCase().trim();
  if (VAGUE_TERMS.has(mentionLower)) {
    suggestions.push({
      type: 'vague',
      message: `"${mention}" is vague and may link incorrectly`,
      action: 'Consider using a more specific term',
      alternatives: getMoreSpecificTerms(mentionLower, entity.entityType)
    });
  }

  // Abbreviation suggestion
  if (mention.length <= 5 && mention === mention.toUpperCase() && /^[A-Z]+$/.test(mention)) {
    suggestions.push({
      type: 'abbreviation',
      message: `"${mention}" is an abbreviation`,
      action: `Consider spelling out: "${linking.topTerm}"`,
      alternatives: [linking.topTerm]
    });
  }

  // Section mismatch suggestion
  if (section && entity.entityType) {
    const mismatch = checkSectionMismatch(section, entity.entityType);
    if (mismatch) {
      suggestions.push({
        type: 'section_mismatch',
        message: mismatch,
        action: 'Verify this is the intended meaning in this context'
      });
    }
  }

  return suggestions;
}

function getMoreSpecificTerms(vagueterm: string, entityType: string): string[] {
  const alternatives: Record<string, Record<string, string[]>> = {
    pain: {
      finding: ['chest pain', 'abdominal pain', 'headache', 'back pain', 'joint pain'],
      procedure: [],
      'body structure': []
    },
    mass: {
      finding: ['tumor', 'neoplasm', 'cyst', 'nodule', 'lesion'],
      procedure: [],
      'body structure': ['tissue mass', 'muscle mass']
    },
    problem: {
      finding: ['disorder', 'condition', 'disease', 'syndrome'],
      procedure: [],
      'body structure': []
    }
  };

  return alternatives[vagueterm]?.[entityType] || [];
}

function checkSectionMismatch(section: string, entityType: string): string | null {
  const sectionEntityExpectations: Record<string, string[]> = {
    'Allergies:': ['finding'],
    'Major Surgical or Invasive Procedure:': ['procedure'],
    'Physical Exam:': ['finding', 'body structure'],
    'Discharge Diagnosis:': ['finding'],
    'Assessment and Plan:': ['finding', 'procedure']
  };

  const expectedTypes = sectionEntityExpectations[section];
  if (expectedTypes && !expectedTypes.includes(entityType)) {
    return `Found "${entityType}" in "${section}" section - usually expects ${expectedTypes.join(' or ')}`;
  }

  return null;
}

export function getConfidenceColor(confidence: ConfidenceLevel): string {
  switch (confidence) {
    case 'high': return 'bg-green-100 border-green-400';
    case 'medium': return 'bg-yellow-100 border-yellow-400';
    case 'low': return 'bg-red-100 border-red-400';
  }
}

export function getEntityTypeColor(entityType: string): string {
  switch (entityType.toLowerCase()) {
    case 'finding': return 'bg-blue-50 border-blue-300';
    case 'procedure': return 'bg-purple-50 border-purple-300';
    case 'body structure': return 'bg-teal-50 border-teal-300';
    default: return 'bg-gray-50 border-gray-300';
  }
}
