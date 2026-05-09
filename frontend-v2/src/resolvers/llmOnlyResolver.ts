import { EntityLinkingResponse, ConceptCandidate, HierarchyResponse } from '../types';
import { LLMProvider } from '../services/llm/types';
import { EntityResolver, ExtractOptions, HealthStatus, ResolverCapabilities } from './types';

export class LLMOnlyResolver implements EntityResolver {
  private llm: LLMProvider;

  capabilities: ResolverCapabilities = {
    supportsHierarchy: false,
    supportsConceptSearch: false,
    requiresLLM: true,
  };

  constructor(llm: LLMProvider) {
    this.llm = llm;
  }

  async extractAndLink(text: string, options: ExtractOptions = {}): Promise<EntityLinkingResponse> {
    const startTime = performance.now();
    const topK = options.topK || 5;

    const spans = await this.llm.extractEntitiesWithCodes(text);

    const entities = spans.map(span => {
      const candidates: ConceptCandidate[] = [];
      if (span.suggestedConceptId) {
        candidates.push({
          conceptId: span.suggestedConceptId,
          term: span.suggestedTerm || span.mention,
          fsn: `${span.suggestedTerm || span.mention} (${span.entityType})`,
          semanticTag: span.entityType,
          score: 0.75,
        });
      }

      return {
        mention: span.mention,
        entityType: span.entityType,
        start: span.start,
        end: span.end,
        candidates: candidates.slice(0, topK),
      };
    });

    return {
      text,
      entities,
      processingTimeMs: performance.now() - startTime,
    };
  }

  async searchConcepts(_term: string, _limit: number): Promise<ConceptCandidate[]> {
    return [];
  }

  async getHierarchy(_conceptId: string): Promise<HierarchyResponse | null> {
    return null;
  }

  async checkHealth(): Promise<HealthStatus> {
    const ok = await this.llm.testConnection();
    return ok
      ? { ok: true, message: 'LLM ready (no concept search)' }
      : { ok: false, message: 'LLM provider not reachable' };
  }
}
