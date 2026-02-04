import { EntityLinkingResponse, LinkedEntity, SNOMEDCandidate, ChatMessage, LLMExplanation } from '../types';

// API configuration
const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000';

interface ApiCandidate {
  concept_id: string;
  score: number;
  term: string;
  fsn: string;
  semantic_tag: string | null;
}

interface ApiEntity {
  mention: string;
  type: string;
  start: number;
  end: number;
  candidates: ApiCandidate[];
}

interface ApiResponse {
  entities: ApiEntity[];
  text: string;
  processing_time_ms: number;
}

interface HealthResponse {
  status: string;
  qdrant_connected: boolean;
  models_loaded: boolean;
  version: string;
}

// Convert API response to our internal format
function mapCandidate(c: ApiCandidate): SNOMEDCandidate {
  return {
    conceptId: c.concept_id,
    score: c.score,
    term: c.term,
    fsn: c.fsn,
    semanticTag: c.semantic_tag || 'unknown',
  };
}

function mapEntity(e: ApiEntity): LinkedEntity {
  return {
    mention: e.mention,
    entityType: e.type,
    start: e.start,
    end: e.end,
    candidates: e.candidates.map(mapCandidate),
  };
}

export async function checkApiHealth(): Promise<HealthResponse | null> {
  try {
    const response = await fetch(`${API_BASE_URL}/health`, {
      method: 'GET',
      headers: { 'Accept': 'application/json' },
    });
    if (!response.ok) return null;
    return response.json();
  } catch {
    return null;
  }
}

// Hierarchy types
export interface ConceptInfo {
  concept_id: string;
  term: string;
  fsn: string;
}

export interface ConceptRelationship {
  type: string;
  type_id: string;
  target: ConceptInfo;
}

export interface HierarchyResponse {
  concept: ConceptInfo;
  parents: ConceptInfo[];
  children: ConceptInfo[];
  children_truncated: boolean;
  relationships: ConceptRelationship[];
}

export async function getConceptHierarchy(conceptId: string): Promise<HierarchyResponse | null> {
  try {
    const response = await fetch(`${API_BASE_URL}/api/v1/concepts/${conceptId}/hierarchy`, {
      method: 'GET',
      headers: { 'Accept': 'application/json' },
    });
    if (!response.ok) return null;
    return response.json();
  } catch {
    return null;
  }
}

export async function checkApiReady(): Promise<boolean> {
  try {
    const response = await fetch(`${API_BASE_URL}/health/ready`, {
      method: 'GET',
      headers: { 'Accept': 'application/json' },
    });
    return response.ok;
  } catch {
    return false;
  }
}

export async function linkEntities(
  text: string,
  topK: number = 5,
  threshold: number = 0.0
): Promise<EntityLinkingResponse> {
  const startTime = performance.now();

  const response = await fetch(`${API_BASE_URL}/api/v1/extract`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'Accept': 'application/json',
    },
    body: JSON.stringify({
      text,
      top_k: topK,
    }),
  });

  if (!response.ok) {
    if (response.status === 503) {
      throw new Error('API is starting up. Please wait for models to load.');
    }
    const error = await response.text();
    throw new Error(`API error: ${error}`);
  }

  const data: ApiResponse = await response.json();

  // Map to internal format and apply threshold filtering
  let entities = data.entities.map(mapEntity);

  // Apply threshold filter (API doesn't support this, so we do it client-side)
  if (threshold > 0) {
    entities = entities.map(entity => ({
      ...entity,
      candidates: entity.candidates.filter(c => c.score >= threshold),
    })).filter(e => e.candidates.length > 0);
  }

  const processingTimeMs = performance.now() - startTime;

  return {
    text: data.text,
    entities,
    processingTimeMs,
  };
}

// Chat API
export interface ChatRequest {
  message: string;
  noteText: string;
  entities: LinkedEntity[];
  annotations: Record<string, string>;
  conversationHistory: ChatMessage[];
}

export interface ChatResponse {
  message: string;
  relatedEntityKey?: string;
}

export async function sendChatMessage(request: ChatRequest): Promise<ChatResponse> {
  const response = await fetch(`${API_BASE_URL}/api/v1/chat`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'Accept': 'application/json',
    },
    body: JSON.stringify({
      message: request.message,
      note_text: request.noteText,
      entities: request.entities.map(e => ({
        mention: e.mention,
        type: e.entityType,
        start: e.start,
        end: e.end,
        top_concept: e.candidates[0]?.conceptId,
        top_score: e.candidates[0]?.score,
      })),
      annotations: request.annotations,
      conversation_history: request.conversationHistory.map(m => ({
        role: m.role,
        content: m.content,
      })),
    }),
  });

  if (!response.ok) {
    throw new Error('Chat API not available');
  }

  const data = await response.json();
  return {
    message: data.message,
    relatedEntityKey: data.related_entity_key,
  };
}

// Explanation API
export interface ExplanationRequest {
  mention: string;
  context: string;
  entityType: string;
  candidates: SNOMEDCandidate[];
}

export async function getExplanation(request: ExplanationRequest): Promise<LLMExplanation> {
  const response = await fetch(`${API_BASE_URL}/api/v1/explain`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'Accept': 'application/json',
    },
    body: JSON.stringify({
      mention: request.mention,
      context: request.context,
      entity_type: request.entityType,
      candidates: request.candidates.map(c => ({
        concept_id: c.conceptId,
        term: c.term,
        score: c.score,
        semantic_tag: c.semanticTag,
      })),
    }),
  });

  if (!response.ok) {
    throw new Error('Explanation API not available');
  }

  const data = await response.json();
  return {
    verdict: data.verdict,
    recommendedConceptId: data.recommended_concept_id,
    reasoning: data.reasoning,
    keyFactors: data.key_factors || [],
    ambiguityNote: data.ambiguity_note,
    alternativeConsiderations: data.alternative_considerations?.map((a: { concept_id: string; reason: string }) => ({
      conceptId: a.concept_id,
      reason: a.reason,
    })),
  };
}

// Example texts: short sentences for quick testing
export const SHORT_EXAMPLES = [
  'Patient has chest pain and fever',
  'Patient presents with shortness of breath and swelling in the lower extremities',
  'Performed laparoscopic cholecystectomy for gallstones',
  'Patient diagnosed with type 2 diabetes mellitus and hypertension',
  'MRI of the brain revealed a lesion in the frontal lobe',
];

// Full clinical notes from MIMIC-IV (de-identified)
export const FULL_NOTE_EXAMPLES = [
  {
    title: 'Discharge Summary - Biliary Pancreatitis',
    text: `Chief Complaint: Biliary pancreatitis

Major Surgical or Invasive Procedure: Laparoscopic cholecystectomy

History of Present Illness:
Patient is a middle-aged man who had severe biliary pancreatitis resulting in pancreatic necrosis for which he was treated with nasojejunal feedings and antibiotics. He was discharged home with oral antibiotics and has recovered well. He now presents for elective laparoscopic cholecystectomy.

Past Medical History:
Hypertension, Type 2 Diabetes Mellitus, Hyperlipidemia

Physical Exam:
Gen: NAD, A&Ox3
CV: RRR, no murmurs
Pulm: CTAB
Abd: Soft, NT/ND, no rebound or guarding

Brief Hospital Course:
Patient underwent laparoscopic cholecystectomy without complications. Tolerated procedure well. Started on clear liquids POD0 and advanced to regular diet. Pain controlled with oral medications.

Discharge Medications:
1. Metformin 1000mg PO BID
2. Lisinopril 10mg PO daily
3. Atorvastatin 40mg PO daily
4. Oxycodone 5mg PO q4-6h PRN pain`,
  },
  {
    title: 'Discharge Summary - Wound Dehiscence',
    text: `Chief Complaint: Wound dehiscence

History of Present Illness:
Patient is a male status post splenectomy readmitted for wound dehiscence.

Past Medical History:
DM, HTN

Physical Exam:
Gen: NAD
Abd: S/NT/ND, wound dehiscence at lateral edge of wound with dehiscence of anterior but not posterior sheath, no erythema, no signs of infection
Ext: WNL

Pertinent Results:
WBC-19.8* RBC-3.60* HGB-10.1* HCT-32.4* PLT COUNT-359

Brief Hospital Course:
The patient was admitted, and a VAC dressing was placed on the wound. VAC therapy was continued with good results. The first scheduled change of the VAC dressing was performed without difficulty and the patient is now discharged home with home health for VAC changes.

Medications on Admission:
Lasix 80mg AM / 40mg PM, Metformin 500mg TID, Humalog sliding scale, NPH 56/50, Dexamethasone 8mg BID

Discharge Medications:
1. Metformin 500 mg PO TID
2. Furosemide 80 mg PO QAM
3. Furosemide 40 mg PO QPM
4. Insulin NPH as directed`,
  },
  {
    title: 'Discharge Summary - Acute MI',
    text: `Chief Complaint: Chest pain

History of Present Illness:
Patient is an elderly male with history of coronary artery disease, prior CABG, hypertension, and hyperlipidemia who presented with acute onset substernal chest pain radiating to left arm associated with diaphoresis and shortness of breath.

Past Medical History:
CAD s/p CABG, CHF (EF 35%), Atrial fibrillation, HTN, HLD, DM2, CKD Stage III

Physical Exam on Admission:
VS: T 98.6, HR 92, BP 145/82, RR 18, O2 96% RA
CV: Irregularly irregular, no murmurs
Pulm: Bibasilar crackles
Ext: 1+ pitting edema bilaterally

Hospital Course:
EKG showed ST elevations in leads V2-V5. Troponin peaked at 12.4. Patient taken for cardiac catheterization which showed 90% stenosis of LAD. Drug-eluting stent placed with good result. Started on dual antiplatelet therapy. Echo showed EF 30% with anterior wall hypokinesis.

Discharge Medications:
1. Aspirin 81mg daily
2. Clopidogrel 75mg daily
3. Metoprolol succinate 50mg daily
4. Lisinopril 5mg daily
5. Atorvastatin 80mg daily
6. Furosemide 40mg daily`,
  },
];

// Combined for backward compatibility
export const EXAMPLE_TEXTS = SHORT_EXAMPLES;
