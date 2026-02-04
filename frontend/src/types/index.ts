// Entity types from the SNOMED pipeline

export type EntityType = 'finding' | 'procedure' | 'body structure';

export type ConfidenceLevel = 'high' | 'medium' | 'low';

export interface Candidate {
  conceptId: string;
  score: number;
  term: string;
  semanticTag?: string;
  source?: string;
}

export interface AmbiguityInfo {
  isAmbiguous: boolean;
  scoreGap: number;
  confidence: ConfidenceLevel;
  reasons: string[];
}

export interface Suggestion {
  type: 'ambiguous' | 'vague' | 'abbreviation' | 'section_mismatch';
  message: string;
  action?: string;
  alternatives?: string[];
}

export interface Entity {
  id: string;
  start: number;
  end: number;
  mention: string;
  detectionScore: number;
  entityType: EntityType;
  section?: string;
  linking: {
    topConcept: string;
    topScore: number;
    topTerm: string;
    topSemanticTag?: string;
    candidates: Candidate[];
  };
  ambiguity: AmbiguityInfo;
  suggestions: Suggestion[];
  // User annotation state
  userSelection?: {
    conceptId: string;
    confirmed: boolean;
    editedMention?: string;
  };
}

export interface AnalysisResult {
  noteId: string;
  text: string;
  entities: Entity[];
  processingTime: number;
}

export interface ConceptDetails {
  conceptId: string;
  preferredTerm: string;
  fullySpecifiedName: string;
  semanticTag: string;
  synonyms: string[];
  parents: Array<{ conceptId: string; term: string }>;
  children: Array<{ conceptId: string; term: string }>;
  definition?: string;
}

// API request/response types
export interface AnalyzeRequest {
  text: string;
  noteId?: string;
}

export interface SaveAnnotationRequest {
  noteId: string;
  entityId: string;
  selectedConceptId: string;
  editedMention?: string;
  confirmed: boolean;
}

// UI State types
export interface EditorState {
  text: string;
  entities: Entity[];
  selectedEntityId: string | null;
  isAnalyzing: boolean;
  lastAnalyzedText: string;
}

// LLM Explanation types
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

export interface ExplanationRequest {
  mention: string;
  context: string;  // Surrounding text
  section?: string;
  entityType: string;
  candidates: Candidate[];
}

// Document-level AI Chat types
export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  timestamp: Date;
}

export interface ChatRequest {
  message: string;
  noteText: string;
  entities: Entity[];
  conversationHistory: ChatMessage[];
}

export type ChatAction =
  | { type: 'replace_text'; find: string; replace: string }
  | { type: 'add_entity_type'; entityType: string }
  | { type: 'select_entity'; entityId: string }
  | { type: 'confirm_all_high_confidence' };

export interface ChatResponse {
  message: string;
  relatedEntities?: string[];  // Entity IDs that are relevant to the response
  action?: ChatAction;  // Optional action to perform
}
