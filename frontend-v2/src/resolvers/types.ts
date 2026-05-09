import { EntityLinkingResponse, ConceptCandidate, HierarchyResponse } from '../types';

export interface ExtractOptions {
  topK?: number;
  threshold?: number;
}

export interface HealthStatus {
  ok: boolean;
  message: string;
}

export interface ResolverCapabilities {
  supportsHierarchy: boolean;
  supportsConceptSearch: boolean;
  requiresLLM: boolean;
}

export interface EntityResolver {
  extractAndLink(text: string, options: ExtractOptions): Promise<EntityLinkingResponse>;
  searchConcepts(term: string, limit: number): Promise<ConceptCandidate[]>;
  getHierarchy(conceptId: string): Promise<HierarchyResponse | null>;
  checkHealth(): Promise<HealthStatus>;
  capabilities: ResolverCapabilities;
}
