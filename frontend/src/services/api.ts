import type { AnalysisResult, Entity, ConceptDetails, AnalyzeRequest, LLMExplanation, ExplanationRequest, ChatRequest, ChatResponse, ChatAction } from '../types';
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

// LLM Explanation generation
function generateMockExplanation(request: ExplanationRequest): LLMExplanation {
  const { mention, section, entityType, candidates } = request;

  if (candidates.length === 0) {
    return {
      verdict: 'uncertain',
      recommendedConceptId: null,
      reasoning: 'No candidate concepts were found for this mention.',
      keyFactors: ['No matches in SNOMED CT vocabulary']
    };
  }

  const [first, second] = candidates;
  const scoreGap = second ? first.score - second.score : 1.0;
  const mentionLower = mention.toLowerCase();

  // Specific explanations based on the mention
  const explanations: Record<string, () => LLMExplanation> = {
    'diabetes': () => ({
      verdict: 'ambiguous' as const,
      recommendedConceptId: null,
      reasoning: `The mention "${mention}" is ambiguous because the note does not specify whether this is Type 1 or Type 2 diabetes. In clinical documentation, unqualified "diabetes" often defaults to Type 2 in adult patients, but this should be confirmed.`,
      keyFactors: [
        'No explicit type specification (Type 1 vs Type 2)',
        'Patient age and context may suggest Type 2',
        'Family history or insulin dependence would clarify'
      ],
      ambiguityNote: 'Consider adding "Type 1" or "Type 2" to clarify the diagnosis.',
      alternativeConsiderations: [
        { conceptId: '44054006', reason: 'Type 2 is more common in adults (90-95% of cases)' },
        { conceptId: '46635009', reason: 'Type 1 if patient is younger or insulin-dependent' }
      ]
    }),

    'diabetes mellitus': () => ({
      verdict: 'ambiguous' as const,
      recommendedConceptId: null,
      reasoning: `"Diabetes mellitus" without type specification is clinically ambiguous. While the general concept (73211009) is valid, specific coding often requires distinguishing between Type 1 and Type 2.`,
      keyFactors: [
        'Generic term covers both types',
        'Billing and research often require specificity',
        'Check medication list for insulin vs oral agents'
      ],
      ambiguityNote: 'Specify Type 1 or Type 2 for precise SNOMED coding.',
      alternativeConsiderations: [
        { conceptId: '44054006', reason: 'Type 2 if on metformin or other oral agents' },
        { conceptId: '46635009', reason: 'Type 1 if on insulin from diagnosis' }
      ]
    }),

    'shortness of breath': () => ({
      verdict: scoreGap < 0.05 ? 'likely' as const : 'confident' as const,
      recommendedConceptId: '267036007',
      reasoning: `"Shortness of breath" maps well to Dyspnea (267036007). While "Difficulty breathing" (230145002) is semantically similar, "Dyspnea" is the preferred clinical term in SNOMED CT and better represents the symptom as described.`,
      keyFactors: [
        'Dyspnea is the standard medical terminology',
        'Higher semantic match with SNOMED preferred terms',
        'Context suggests respiratory symptom, not mechanical obstruction'
      ]
    }),

    'sob': () => ({
      verdict: 'likely' as const,
      recommendedConceptId: '267036007',
      reasoning: `"SOB" is a common abbreviation for "Shortness of Breath" which maps to Dyspnea (267036007). However, abbreviations can be ambiguous - in rare contexts SOB could mean something else.`,
      keyFactors: [
        'Standard medical abbreviation for dyspnea',
        'Context confirms respiratory meaning',
        'Consider spelling out for clarity'
      ],
      ambiguityNote: 'Consider using the full term "shortness of breath" to avoid abbreviation ambiguity.'
    }),

    'chest pain': () => ({
      verdict: 'confident' as const,
      recommendedConceptId: '29857009',
      reasoning: `"Chest pain" is a clear match for SNOMED concept 29857009. The general "Chest pain" concept is appropriate unless there are specific qualifiers (acute, chronic, pleuritic) that would suggest a more specific concept.`,
      keyFactors: [
        'Direct terminology match',
        'No qualifiers suggesting specific subtype',
        'Appropriate for initial documentation'
      ]
    }),

    'pain': () => ({
      verdict: 'uncertain' as const,
      recommendedConceptId: null,
      reasoning: `The standalone term "pain" is too vague for accurate SNOMED coding. Pain should be qualified with location (chest pain, abdominal pain), character (sharp, dull), or timing to enable proper concept mapping.`,
      keyFactors: [
        'No anatomical location specified',
        'No pain characteristics described',
        'Multiple possible SNOMED concepts'
      ],
      ambiguityNote: 'Specify the location and character of pain (e.g., "chest pain", "sharp abdominal pain").'
    }),

    'hypertension': () => ({
      verdict: 'confident' as const,
      recommendedConceptId: '38341003',
      reasoning: `"Hypertension" clearly maps to Essential hypertension (38341003). This is the standard SNOMED concept for high blood pressure without secondary cause specified.`,
      keyFactors: [
        'Standard clinical terminology',
        'Primary/essential hypertension assumed unless secondary cause noted',
        'High confidence match'
      ]
    }),

    'htn': () => ({
      verdict: 'confident' as const,
      recommendedConceptId: '38341003',
      reasoning: `"HTN" is the universally recognized abbreviation for Hypertension, mapping to concept 38341003. This abbreviation is unambiguous in clinical contexts.`,
      keyFactors: [
        'Standard, unambiguous medical abbreviation',
        'Context confirms cardiovascular meaning'
      ]
    }),

    'copd': () => ({
      verdict: 'confident' as const,
      recommendedConceptId: '13645005',
      reasoning: `"COPD" (Chronic Obstructive Pulmonary Disease) is a well-defined clinical entity with a direct SNOMED mapping (13645005). This abbreviation is unambiguous in medical contexts.`,
      keyFactors: [
        'Specific disease entity',
        'Standard medical abbreviation',
        'No alternative interpretations in clinical context'
      ]
    }),

    'appendectomy': () => ({
      verdict: 'confident' as const,
      recommendedConceptId: '80146002',
      reasoning: `"Appendectomy" has a direct, unambiguous mapping to SNOMED procedure concept 80146002. This is a specific surgical procedure with no alternative interpretations.`,
      keyFactors: [
        'Specific surgical procedure',
        'Direct terminology match',
        'No qualifier needed'
      ]
    }),

    'fever': () => ({
      verdict: 'confident' as const,
      recommendedConceptId: '386661006',
      reasoning: `"Fever" maps directly to SNOMED finding 386661006. This is a clear clinical term with unambiguous meaning.`,
      keyFactors: [
        'Standard clinical terminology',
        'Direct concept match',
        'Synonymous with pyrexia in SNOMED'
      ]
    })
  };

  // Check for specific explanations
  for (const [key, explanationFn] of Object.entries(explanations)) {
    if (mentionLower === key || mentionLower.includes(key)) {
      return explanationFn();
    }
  }

  // Generic explanation based on scores
  if (scoreGap >= 0.1) {
    return {
      verdict: 'confident',
      recommendedConceptId: first.conceptId,
      reasoning: `"${mention}" has a strong match to "${first.term}" with a confidence score of ${(first.score * 100).toFixed(0)}%. The score gap to the next candidate is significant (${(scoreGap * 100).toFixed(0)}%), indicating high certainty.`,
      keyFactors: [
        `High similarity score (${(first.score * 100).toFixed(0)}%)`,
        `Clear separation from alternatives`,
        `Semantic tag "${first.semanticTag}" matches entity type "${entityType}"`
      ]
    };
  } else if (scoreGap >= 0.03) {
    return {
      verdict: 'likely',
      recommendedConceptId: first.conceptId,
      reasoning: `"${mention}" likely maps to "${first.term}" (${(first.score * 100).toFixed(0)}%), though "${second?.term}" (${(second?.score ? second.score * 100 : 0).toFixed(0)}%) is also a reasonable match. The top candidate is recommended based on slightly higher semantic similarity.`,
      keyFactors: [
        `Moderate confidence (${(first.score * 100).toFixed(0)}%)`,
        `Close alternative exists`,
        section ? `Context in "${section}" section supports this interpretation` : 'Review context for confirmation'
      ],
      alternativeConsiderations: second ? [
        { conceptId: second.conceptId, reason: `Similar match at ${(second.score * 100).toFixed(0)}%` }
      ] : undefined
    };
  } else {
    return {
      verdict: 'ambiguous',
      recommendedConceptId: null,
      reasoning: `"${mention}" has multiple equally valid interpretations. "${first.term}" and "${second?.term}" have nearly identical scores (${(first.score * 100).toFixed(0)}% vs ${(second?.score ? second.score * 100 : 0).toFixed(0)}%), making automated selection unreliable.`,
      keyFactors: [
        'Multiple concepts match equally well',
        'Score difference is below confidence threshold',
        'Clinical context review required'
      ],
      ambiguityNote: 'Please review the clinical context and select the most appropriate concept manually.',
      alternativeConsiderations: candidates.slice(0, 3).map(c => ({
        conceptId: c.conceptId,
        reason: `${c.term} (${(c.score * 100).toFixed(0)}%)`
      }))
    };
  }
}

export async function getExplanation(request: ExplanationRequest): Promise<LLMExplanation> {
  if (USE_MOCK) {
    // Simulate LLM thinking time
    await new Promise(resolve => setTimeout(resolve, 600 + Math.random() * 400));
    return generateMockExplanation(request);
  }

  const response = await fetch(`${API_BASE}/explain`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(request)
  });

  if (!response.ok) {
    throw new Error(`API error: ${response.statusText}`);
  }

  return response.json();
}

// Document-level AI Chat
function generateMockChatResponse(request: ChatRequest): ChatResponse {
  const { message, entities, noteText } = request;
  const messageLower = message.toLowerCase();

  // === ACTIONABLE COMMANDS ===

  // Command: "change X to Y" or "replace X with Y"
  const changeMatch = message.match(/(?:change|replace)\s+[""']?(.+?)[""']?\s+(?:to|with)\s+[""']?(.+?)[""']?$/i);
  if (changeMatch) {
    const [, findText, replaceText] = changeMatch;
    const findLower = findText.toLowerCase().trim();
    const replaceTrimmed = replaceText.trim();

    // Check if the text exists in the note
    if (noteText.toLowerCase().includes(findLower)) {
      return {
        message: `I'll replace "${findText}" with "${replaceTrimmed}" in the note. This will update the text and re-analyze the entities.`,
        action: { type: 'replace_text', find: findText.trim(), replace: replaceTrimmed }
      };
    } else {
      return {
        message: `I couldn't find "${findText}" in the note. Please check the spelling or try a different phrase.`
      };
    }
  }

  // Command: "tag medications" or "find medications"
  if (messageLower.includes('tag medication') || messageLower.includes('find medication') ||
      messageLower.includes('detect medication') || messageLower.includes('add medication')) {
    return {
      message: `**Medication Detection**\n\nI'll scan for medication mentions. Common medications in this note:\n\n` +
        `- **Metformin** - oral antidiabetic\n` +
        `- **Lisinopril** - ACE inhibitor for hypertension\n\n` +
        `Note: Medication tagging requires the "medication" entity type to be enabled. This will be added in the next analysis.`,
      action: { type: 'add_entity_type', entityType: 'medication' }
    };
  }

  // Command: "confirm all" or "accept all high confidence"
  if ((messageLower.includes('confirm all') || messageLower.includes('accept all')) &&
      (messageLower.includes('high') || messageLower.includes('confident') || !messageLower.includes('review'))) {
    const highConfidence = entities.filter(e =>
      e.ambiguity.confidence === 'high' && !e.ambiguity.isAmbiguous && !e.userSelection?.confirmed
    );
    if (highConfidence.length === 0) {
      return {
        message: 'All high-confidence entities are already confirmed or there are none to confirm.'
      };
    }
    return {
      message: `I'll confirm all **${highConfidence.length} high-confidence entities** automatically. You'll still need to review the ambiguous ones manually.`,
      action: { type: 'confirm_all_high_confidence' }
    };
  }

  // Command: "go to X" or "show X" or "select X"
  const selectMatch = message.match(/(?:go to|show|select|find)\s+[""']?(.+?)[""']?$/i);
  if (selectMatch && !messageLower.includes('medication')) {
    const searchTerm = selectMatch[1].toLowerCase().trim();
    const matchingEntity = entities.find(e =>
      e.mention.toLowerCase().includes(searchTerm) ||
      e.linking.topTerm.toLowerCase().includes(searchTerm)
    );
    if (matchingEntity) {
      return {
        message: `Selecting "${matchingEntity.mention}" - mapped to ${matchingEntity.linking.topTerm} (${(matchingEntity.linking.topScore * 100).toFixed(0)}% confidence).`,
        action: { type: 'select_entity', entityId: matchingEntity.id },
        relatedEntities: [matchingEntity.id]
      };
    } else {
      return {
        message: `I couldn't find an entity matching "${selectMatch[1]}". Try clicking directly on the highlighted text in the note.`
      };
    }
  }

  // === INFORMATIONAL RESPONSES ===

  // Count entities by type and status
  const findings = entities.filter(e => e.entityType === 'finding');
  const procedures = entities.filter(e => e.entityType === 'procedure');
  const bodyStructures = entities.filter(e => e.entityType === 'body structure');
  const ambiguous = entities.filter(e => e.ambiguity.isAmbiguous);
  const confirmed = entities.filter(e => e.userSelection?.confirmed);

  // Pattern-based responses
  if (messageLower.includes('summary') || messageLower.includes('overview')) {
    return {
      message: `**Document Summary**\n\nI found **${entities.length} clinical entities** in this note:\n\n` +
        `- **${findings.length}** clinical findings\n` +
        `- **${procedures.length}** procedures\n` +
        `- **${bodyStructures.length}** body structures\n\n` +
        (ambiguous.length > 0
          ? `**${ambiguous.length} entities need attention** due to ambiguity (${ambiguous.map(e => `"${e.mention}"`).join(', ')}).`
          : 'All entities have clear mappings.') +
        (confirmed.length > 0 ? `\n\n${confirmed.length} of ${entities.length} entities have been confirmed.` : ''),
      relatedEntities: ambiguous.map(e => e.id)
    };
  }

  if (messageLower.includes('ambiguous') || messageLower.includes('unclear') || messageLower.includes('problem')) {
    if (ambiguous.length === 0) {
      return {
        message: 'Great news! All detected entities have clear SNOMED-CT mappings with high confidence. No ambiguous terms were found.'
      };
    }
    return {
      message: `**Ambiguous Entities**\n\nI found **${ambiguous.length} ambiguous terms** that need your review:\n\n` +
        ambiguous.map(e => {
          const reasons = e.ambiguity.reasons.join(', ');
          return `- **"${e.mention}"** - ${reasons}. Top candidate: ${e.linking.topTerm} (${(e.linking.topScore * 100).toFixed(0)}%)`;
        }).join('\n') +
        '\n\nClick on each highlighted term to see candidate concepts and select the correct one.',
      relatedEntities: ambiguous.map(e => e.id)
    };
  }

  if (messageLower.includes('diabetes')) {
    const diabetesEntities = entities.filter(e => e.mention.toLowerCase().includes('diabetes'));
    if (diabetesEntities.length > 0) {
      return {
        message: `**About "diabetes" in this note**\n\nThe term "diabetes" appears without type specification. In SNOMED-CT, diabetes can map to:\n\n` +
          `- **Diabetes mellitus (73211009)** - generic term\n` +
          `- **Type 2 diabetes mellitus (44054006)** - most common in adults\n` +
          `- **Type 1 diabetes mellitus (46635009)** - autoimmune, insulin-dependent\n\n` +
          `**Recommendation:** Check the patient's medication list. If on metformin or other oral agents, likely Type 2. If on insulin from diagnosis, consider Type 1.\n\n` +
          `Would you like me to explain the clinical differences?`,
        relatedEntities: diabetesEntities.map(e => e.id)
      };
    }
  }

  if (messageLower.includes('confirm') || messageLower.includes('approve')) {
    const unconfirmed = entities.filter(e => !e.userSelection?.confirmed);
    if (unconfirmed.length === 0) {
      return {
        message: 'All entities have been confirmed. You can export the annotations or continue editing.'
      };
    }
    return {
      message: `**Pending Confirmations**\n\n${unconfirmed.length} entities still need your confirmation:\n\n` +
        unconfirmed.slice(0, 5).map(e => `- "${e.mention}" → ${e.linking.topTerm}`).join('\n') +
        (unconfirmed.length > 5 ? `\n- ...and ${unconfirmed.length - 5} more` : '') +
        '\n\nUse the arrow keys to navigate and Enter to confirm each entity.',
      relatedEntities: unconfirmed.slice(0, 5).map(e => e.id)
    };
  }

  if (messageLower.includes('chest pain')) {
    const cpEntities = entities.filter(e => e.mention.toLowerCase().includes('chest pain'));
    return {
      message: `**About Chest Pain Coding**\n\nChest pain can be coded specifically based on characteristics:\n\n` +
        `- **Chest pain (29857009)** - general, unspecified\n` +
        `- **Acute chest pain (274668005)** - sudden onset\n` +
        `- **Atypical chest pain** - not cardiac in nature\n` +
        `- **Pleuritic chest pain** - worsens with breathing\n\n` +
        `The note mentions "${cpEntities[0]?.mention || 'chest pain'}" which has been mapped to the general concept. If more specific characteristics are documented, consider a more specific code.`,
      relatedEntities: cpEntities.map(e => e.id)
    };
  }

  if (messageLower.includes('help') || messageLower.includes('how do i') || messageLower.includes('what can')) {
    return {
      message: `**How I Can Help**\n\n` +
        `**Questions:**\n` +
        `- "Give me a summary" - Overview of entities\n` +
        `- "What's ambiguous?" - List entities needing review\n` +
        `- "Tell me about [term]" - Explain coding\n\n` +
        `**Commands:**\n` +
        `- "Change [text] to [new text]" - Edit the note\n` +
        `- "Tag medications" - Detect medication entities\n` +
        `- "Confirm all high confidence" - Auto-confirm clear matches\n` +
        `- "Go to [term]" - Select an entity\n\n` +
        `Try: "change diabetes to Type 2 diabetes"`
    };
  }

  if (messageLower.includes('abbreviation') || messageLower.includes('abbrev')) {
    const abbrevEntities = entities.filter(e =>
      e.suggestions.some(s => s.type === 'abbreviation')
    );
    if (abbrevEntities.length === 0) {
      return {
        message: 'No abbreviation-related issues were flagged in this note. All terms are either spelled out or are unambiguous standard abbreviations.'
      };
    }
    return {
      message: `**Abbreviations Found**\n\nThe following abbreviations were detected:\n\n` +
        abbrevEntities.map(e => `- **${e.mention}** → likely means "${e.linking.topTerm}"`).join('\n') +
        '\n\nWhile these are standard medical abbreviations, consider spelling them out for clarity in formal documentation.',
      relatedEntities: abbrevEntities.map(e => e.id)
    };
  }

  // Default response
  return {
    message: `I can help you understand the SNOMED-CT coding for this clinical note. Here's what I can tell you:\n\n` +
      `- This note contains **${entities.length} detected entities**\n` +
      `- **${ambiguous.length}** need review due to ambiguity\n` +
      `- **${confirmed.length}** have been confirmed\n\n` +
      `Try asking me:\n- "Give me a summary"\n- "What's ambiguous?"\n- "Tell me about [specific term]"`
  };
}

export async function sendChatMessage(request: ChatRequest): Promise<ChatResponse> {
  if (USE_MOCK) {
    // Simulate LLM response time
    await new Promise(resolve => setTimeout(resolve, 500 + Math.random() * 500));
    return generateMockChatResponse(request);
  }

  const response = await fetch(`${API_BASE}/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(request)
  });

  if (!response.ok) {
    throw new Error(`API error: ${response.statusText}`);
  }

  return response.json();
}
