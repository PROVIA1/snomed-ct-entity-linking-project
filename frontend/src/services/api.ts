import type { AnalysisResult, Entity, ConceptDetails, AnalyzeRequest } from '../types';
import { detectAmbiguity, generateSuggestions } from '../utils/ambiguity';

// Toggle this to use real API when available
const USE_MOCK = true;
const API_BASE = '/api';

// Simulated processing delay
const MOCK_DELAY = 800;

// Mock SNOMED concepts database
const MOCK_CONCEPTS: Record<string, { term: string; tag: string; synonyms: string[] }> = {
  '29857009': { term: 'Chest pain', tag: 'finding', synonyms: ['Thoracic pain', 'Chest discomfort'] },
  '274668005': { term: 'Acute chest pain', tag: 'finding', synonyms: ['Sudden chest pain'] },
  '267036007': { term: 'Dyspnea', tag: 'finding', synonyms: ['Shortness of breath', 'Breathlessness', 'SOB'] },
  '230145002': { term: 'Difficulty breathing', tag: 'finding', synonyms: ['Breathing difficulty'] },
  '73211009': { term: 'Diabetes mellitus', tag: 'disorder', synonyms: ['Diabetes', 'DM'] },
  '44054006': { term: 'Type 2 diabetes mellitus', tag: 'disorder', synonyms: ['T2DM', 'Type II diabetes'] },
  '46635009': { term: 'Type 1 diabetes mellitus', tag: 'disorder', synonyms: ['T1DM', 'Type I diabetes'] },
  '386661006': { term: 'Fever', tag: 'finding', synonyms: ['Pyrexia', 'Febrile', 'Elevated temperature'] },
  '25064002': { term: 'Headache', tag: 'finding', synonyms: ['Cephalgia', 'Head pain'] },
  '22298006': { term: 'Myocardial infarction', tag: 'disorder', synonyms: ['Heart attack', 'MI', 'AMI'] },
  '84114007': { term: 'Heart failure', tag: 'disorder', synonyms: ['Cardiac failure', 'CHF', 'HF'] },
  '195967001': { term: 'Asthma', tag: 'disorder', synonyms: ['Bronchial asthma'] },
  '38341003': { term: 'Hypertension', tag: 'disorder', synonyms: ['High blood pressure', 'HTN', 'Elevated BP'] },
  '13645005': { term: 'COPD', tag: 'disorder', synonyms: ['Chronic obstructive pulmonary disease'] },
  '80146002': { term: 'Appendectomy', tag: 'procedure', synonyms: ['Removal of appendix'] },
  '387713003': { term: 'Surgical procedure', tag: 'procedure', synonyms: ['Surgery', 'Operation'] },
  '302509004': { term: 'Heart', tag: 'body structure', synonyms: ['Cardiac structure'] },
  '39607008': { term: 'Lung', tag: 'body structure', synonyms: ['Pulmonary structure'] },
  '181268008': { term: 'Abdomen', tag: 'body structure', synonyms: ['Abdominal region'] },
};

// Pattern matching for mock entity extraction
const ENTITY_PATTERNS: Array<{
  pattern: RegExp;
  conceptId: string;
  type: 'finding' | 'procedure' | 'body structure';
  score: number;
  alternates?: Array<{ conceptId: string; score: number }>;
}> = [
  {
    pattern: /chest\s+pain/gi,
    conceptId: '29857009',
    type: 'finding',
    score: 0.91,
    alternates: [{ conceptId: '274668005', score: 0.85 }]
  },
  {
    pattern: /shortness\s+of\s+breath|dyspnea|SOB/gi,
    conceptId: '267036007',
    type: 'finding',
    score: 0.89,
    alternates: [{ conceptId: '230145002', score: 0.87 }] // Close scores = ambiguous
  },
  {
    pattern: /diabetes(?:\s+mellitus)?/gi,
    conceptId: '73211009',
    type: 'finding',
    score: 0.78,
    alternates: [
      { conceptId: '44054006', score: 0.76 }, // Type 2 - very close!
      { conceptId: '46635009', score: 0.74 }  // Type 1
    ]
  },
  {
    pattern: /fever|pyrexia/gi,
    conceptId: '386661006',
    type: 'finding',
    score: 0.95
  },
  {
    pattern: /headache|cephalgia/gi,
    conceptId: '25064002',
    type: 'finding',
    score: 0.93
  },
  {
    pattern: /heart\s+attack|myocardial\s+infarction|MI\b/gi,
    conceptId: '22298006',
    type: 'finding',
    score: 0.88
  },
  {
    pattern: /heart\s+failure|CHF/gi,
    conceptId: '84114007',
    type: 'finding',
    score: 0.90
  },
  {
    pattern: /asthma/gi,
    conceptId: '195967001',
    type: 'finding',
    score: 0.94
  },
  {
    pattern: /hypertension|high\s+blood\s+pressure|HTN/gi,
    conceptId: '38341003',
    type: 'finding',
    score: 0.92
  },
  {
    pattern: /COPD/gi,
    conceptId: '13645005',
    type: 'finding',
    score: 0.91
  },
  {
    pattern: /appendectomy/gi,
    conceptId: '80146002',
    type: 'procedure',
    score: 0.96
  },
  {
    pattern: /surgery|surgical\s+procedure/gi,
    conceptId: '387713003',
    type: 'procedure',
    score: 0.72 // Lower score - vague
  },
  {
    pattern: /heart\b(?!\s+attack|\s+failure)/gi,
    conceptId: '302509004',
    type: 'body structure',
    score: 0.88
  },
  {
    pattern: /lung[s]?/gi,
    conceptId: '39607008',
    type: 'body structure',
    score: 0.90
  },
  {
    pattern: /abdomen|abdominal/gi,
    conceptId: '181268008',
    type: 'body structure',
    score: 0.87
  },
  {
    pattern: /\bpain\b/gi, // Standalone "pain" - vague
    conceptId: '29857009',
    type: 'finding',
    score: 0.55
  }
];

function mockExtractEntities(text: string): Entity[] {
  const entities: Entity[] = [];
  const usedRanges: Array<[number, number]> = [];

  // Check for overlaps
  const overlaps = (start: number, end: number): boolean => {
    return usedRanges.some(([s, e]) => !(end <= s || start >= e));
  };

  for (const { pattern, conceptId, type, score, alternates } of ENTITY_PATTERNS) {
    pattern.lastIndex = 0;
    let match;

    while ((match = pattern.exec(text)) !== null) {
      const start = match.index;
      const end = start + match[0].length;

      if (overlaps(start, end)) continue;
      usedRanges.push([start, end]);

      const concept = MOCK_CONCEPTS[conceptId];
      const candidates = [
        {
          conceptId,
          score: score + (Math.random() * 0.02 - 0.01), // Small variation
          term: concept?.term || 'Unknown',
          semanticTag: concept?.tag,
          source: 'snomed'
        },
        ...(alternates || []).map(alt => {
          const altConcept = MOCK_CONCEPTS[alt.conceptId];
          return {
            conceptId: alt.conceptId,
            score: alt.score + (Math.random() * 0.02 - 0.01),
            term: altConcept?.term || 'Unknown',
            semanticTag: altConcept?.tag,
            source: 'snomed'
          };
        })
      ].sort((a, b) => b.score - a.score);

      const ambiguity = detectAmbiguity(match[0], candidates, type);

      const entity: Entity = {
        id: `e-${start}-${end}`,
        start,
        end,
        mention: match[0],
        detectionScore: 0.85 + Math.random() * 0.1,
        entityType: type,
        section: undefined, // Could parse sections in real impl
        linking: {
          topConcept: candidates[0].conceptId,
          topScore: candidates[0].score,
          topTerm: candidates[0].term,
          topSemanticTag: candidates[0].semanticTag,
          candidates
        },
        ambiguity,
        suggestions: []
      };

      entity.suggestions = generateSuggestions(entity);
      entities.push(entity);
    }
  }

  return entities.sort((a, b) => a.start - b.start);
}

export async function analyzeNote(request: AnalyzeRequest): Promise<AnalysisResult> {
  if (USE_MOCK) {
    await new Promise(resolve => setTimeout(resolve, MOCK_DELAY));

    const entities = mockExtractEntities(request.text);

    return {
      noteId: request.noteId || `note-${Date.now()}`,
      text: request.text,
      entities,
      processingTime: MOCK_DELAY
    };
  }

  const response = await fetch(`${API_BASE}/analyze`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(request)
  });

  if (!response.ok) {
    throw new Error(`API error: ${response.statusText}`);
  }

  return response.json();
}

export async function getConceptDetails(conceptId: string): Promise<ConceptDetails> {
  if (USE_MOCK) {
    await new Promise(resolve => setTimeout(resolve, 200));

    const concept = MOCK_CONCEPTS[conceptId];
    if (!concept) {
      throw new Error(`Concept not found: ${conceptId}`);
    }

    return {
      conceptId,
      preferredTerm: concept.term,
      fullySpecifiedName: `${concept.term} (${concept.tag})`,
      semanticTag: concept.tag,
      synonyms: concept.synonyms,
      parents: [{ conceptId: '138875005', term: 'SNOMED CT Concept' }],
      children: [],
      definition: `A ${concept.tag} representing ${concept.term.toLowerCase()}.`
    };
  }

  const response = await fetch(`${API_BASE}/concept/${conceptId}`);
  if (!response.ok) {
    throw new Error(`API error: ${response.statusText}`);
  }

  return response.json();
}

export async function saveAnnotation(
  noteId: string,
  entityId: string,
  selectedConceptId: string,
  confirmed: boolean
): Promise<void> {
  if (USE_MOCK) {
    await new Promise(resolve => setTimeout(resolve, 100));
    console.log('Mock save:', { noteId, entityId, selectedConceptId, confirmed });
    return;
  }

  const response = await fetch(`${API_BASE}/annotations`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ noteId, entityId, selectedConceptId, confirmed })
  });

  if (!response.ok) {
    throw new Error(`API error: ${response.statusText}`);
  }
}
