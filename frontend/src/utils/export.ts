import type { Entity } from '../types';

export interface ExportedAnnotation {
  noteId: string;
  exportedAt: string;
  originalText: string;
  annotations: Array<{
    id: string;
    mention: string;
    start: number;
    end: number;
    entityType: string;
    conceptId: string;
    conceptTerm: string;
    semanticTag?: string;
    confidence: number;
    status: 'confirmed' | 'auto-accepted' | 'skipped' | 'pending';
    wasAmbiguous: boolean;
    reviewRequired: boolean;
  }>;
  summary: {
    totalEntities: number;
    confirmed: number;
    autoAccepted: number;
    skipped: number;
    pending: number;
  };
}

export function exportAnnotations(
  noteId: string,
  text: string,
  entities: Entity[]
): ExportedAnnotation {
  const annotations = entities.map(entity => {
    let status: 'confirmed' | 'auto-accepted' | 'skipped' | 'pending';

    if (entity.userSelection?.confirmed) {
      status = 'confirmed';
    } else if (entity.ambiguity.confidence === 'high' && !entity.ambiguity.isAmbiguous) {
      status = 'auto-accepted';
    } else if (entity.userSelection && !entity.userSelection.confirmed) {
      status = 'skipped';
    } else {
      status = 'pending';
    }

    const selectedConceptId = entity.userSelection?.conceptId || entity.linking.topConcept;
    const selectedCandidate = entity.linking.candidates.find(c => c.conceptId === selectedConceptId);

    return {
      id: entity.id,
      mention: entity.mention,
      start: entity.start,
      end: entity.end,
      entityType: entity.entityType,
      conceptId: selectedConceptId,
      conceptTerm: selectedCandidate?.term || entity.linking.topTerm,
      semanticTag: selectedCandidate?.semanticTag || entity.linking.topSemanticTag,
      confidence: selectedCandidate?.score || entity.linking.topScore,
      status,
      wasAmbiguous: entity.ambiguity.isAmbiguous,
      reviewRequired: entity.ambiguity.isAmbiguous || entity.ambiguity.confidence !== 'high'
    };
  });

  const summary = {
    totalEntities: entities.length,
    confirmed: annotations.filter(a => a.status === 'confirmed').length,
    autoAccepted: annotations.filter(a => a.status === 'auto-accepted').length,
    skipped: annotations.filter(a => a.status === 'skipped').length,
    pending: annotations.filter(a => a.status === 'pending').length
  };

  return {
    noteId,
    exportedAt: new Date().toISOString(),
    originalText: text,
    annotations,
    summary
  };
}

export function downloadJson(data: ExportedAnnotation, filename: string) {
  const json = JSON.stringify(data, null, 2);
  const blob = new Blob([json], { type: 'application/json' });
  const url = URL.createObjectURL(blob);

  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}
