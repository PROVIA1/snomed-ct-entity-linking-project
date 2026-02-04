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
