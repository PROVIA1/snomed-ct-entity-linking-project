import { EntityLinkingResponse, LinkedEntity, SNOMEDCandidate } from '../types';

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

export const EXAMPLE_TEXTS = [
  'Patient has chest pain and fever',
  'Patient presents with shortness of breath and swelling in the lower extremities',
  'Performed laparoscopic cholecystectomy for gallstones',
  'Patient diagnosed with type 2 diabetes mellitus and hypertension',
  'MRI of the brain revealed a lesion in the frontal lobe',
];
