import { LinkedEntity, ExportedAnnotation, AnnotationStatus, NOT_LINKED, isAmbiguous } from '../types';

export function exportAnnotations(
  text: string,
  entities: LinkedEntity[],
  annotations: Record<string, string>,
  getEntityKey: (entity: LinkedEntity) => string,
  noteId: string = 'note-' + Date.now()
): ExportedAnnotation {
  const exportedAnnotations = entities.map(entity => {
    const key = getEntityKey(entity);
    const annotation = annotations[key];
    const isReviewed = !!annotation;
    const isNotLinked = annotation === NOT_LINKED;
    const topScore = entity.candidates[0]?.score ?? 0;
    const wasAmbiguous = isAmbiguous(entity.candidates);

    // Determine status
    let status: AnnotationStatus;
    if (isNotLinked) {
      status = 'skipped';
    } else if (isReviewed) {
      status = 'confirmed';
    } else if (topScore >= 0.85 && !wasAmbiguous) {
      status = 'auto-accepted';
    } else {
      status = 'pending';
    }

    // Get selected concept
    const selectedConceptId = isNotLinked ? null : (annotation || entity.candidates[0]?.conceptId || null);
    const selectedCandidate = selectedConceptId
      ? entity.candidates.find(c => c.conceptId === selectedConceptId)
      : null;

    return {
      mention: entity.mention,
      start: entity.start,
      end: entity.end,
      entityType: entity.entityType,
      conceptId: selectedConceptId,
      conceptTerm: selectedCandidate?.term || null,
      semanticTag: selectedCandidate?.semanticTag,
      confidence: selectedCandidate?.score || topScore,
      status,
      wasAmbiguous,
      notLinked: isNotLinked,
    };
  });

  // Calculate summary
  const summary = {
    totalEntities: entities.length,
    confirmed: exportedAnnotations.filter(a => a.status === 'confirmed').length,
    autoAccepted: exportedAnnotations.filter(a => a.status === 'auto-accepted').length,
    notLinked: exportedAnnotations.filter(a => a.notLinked).length,
    pending: exportedAnnotations.filter(a => a.status === 'pending').length,
  };

  return {
    noteId,
    exportedAt: new Date().toISOString(),
    originalText: text,
    annotations: exportedAnnotations,
    summary,
  };
}

export function downloadJson(data: ExportedAnnotation, filename: string = 'annotations.json') {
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
