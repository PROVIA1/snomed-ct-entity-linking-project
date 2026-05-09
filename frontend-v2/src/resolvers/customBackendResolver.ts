import { EntityLinkingResponse, ConceptCandidate, HierarchyResponse, ConceptInfo } from '../types';
import { EntityResolver, ExtractOptions, HealthStatus, ResolverCapabilities } from './types';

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

interface ApiHierarchyResponse {
  concept: { concept_id: string; term: string; fsn: string };
  parents: Array<{ concept_id: string; term: string; fsn: string }>;
  children: Array<{ concept_id: string; term: string; fsn: string }>;
  children_truncated: boolean;
  relationships: Array<{ type: string; type_id: string; target: { concept_id: string; term: string; fsn: string } }>;
}

function mapCandidate(c: ApiCandidate): ConceptCandidate {
  return {
    conceptId: c.concept_id,
    score: c.score,
    term: c.term,
    fsn: c.fsn,
    semanticTag: c.semantic_tag || 'unknown',
  };
}

function mapConceptInfo(c: { concept_id: string; term: string; fsn: string }): ConceptInfo {
  return { conceptId: c.concept_id, term: c.term, fsn: c.fsn };
}

export class CustomBackendResolver implements EntityResolver {
  private baseUrl: string;

  capabilities: ResolverCapabilities = {
    supportsHierarchy: true,
    supportsConceptSearch: false,
    requiresLLM: false,
  };

  constructor(baseUrl: string) {
    this.baseUrl = baseUrl.replace(/\/$/, '');
  }

  async extractAndLink(text: string, options: ExtractOptions = {}): Promise<EntityLinkingResponse> {
    const startTime = performance.now();

    const response = await fetch(`${this.baseUrl}/api/v1/extract`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Accept': 'application/json' },
      body: JSON.stringify({ text, top_k: options.topK || 5 }),
    });

    if (!response.ok) {
      if (response.status === 503) throw new Error('Backend is starting up. Please wait for models to load.');
      throw new Error(`Backend error: ${await response.text()}`);
    }

    const data: ApiResponse = await response.json();

    let entities = data.entities.map(e => ({
      mention: e.mention,
      entityType: e.type,
      start: e.start,
      end: e.end,
      candidates: e.candidates.map(mapCandidate),
    }));

    const threshold = options.threshold || 0;
    if (threshold > 0) {
      entities = entities.map(entity => ({
        ...entity,
        candidates: entity.candidates.filter(c => c.score >= threshold),
      })).filter(e => e.candidates.length > 0);
    }

    return {
      text: data.text,
      entities,
      processingTimeMs: performance.now() - startTime,
    };
  }

  async searchConcepts(_term: string, _limit: number): Promise<ConceptCandidate[]> {
    return [];
  }

  async getHierarchy(conceptId: string): Promise<HierarchyResponse | null> {
    try {
      const response = await fetch(`${this.baseUrl}/api/v1/concepts/${conceptId}/hierarchy`, {
        headers: { 'Accept': 'application/json' },
      });
      if (!response.ok) return null;

      const data: ApiHierarchyResponse = await response.json();
      return {
        concept: mapConceptInfo(data.concept),
        parents: data.parents.map(mapConceptInfo),
        children: data.children.map(mapConceptInfo),
        childrenTruncated: data.children_truncated,
        relationships: data.relationships.map(r => ({
          type: r.type,
          typeId: r.type_id,
          target: mapConceptInfo(r.target),
        })),
      };
    } catch {
      return null;
    }
  }

  async checkHealth(): Promise<HealthStatus> {
    try {
      const response = await fetch(`${this.baseUrl}/health`, {
        headers: { 'Accept': 'application/json' },
      });
      if (!response.ok) return { ok: false, message: 'Backend not reachable' };
      const data = await response.json();
      if (data.status === 'healthy' && data.models_loaded) {
        return { ok: true, message: 'Backend ready' };
      }
      return { ok: false, message: 'Backend starting up...' };
    } catch {
      return { ok: false, message: 'Backend offline' };
    }
  }
}
