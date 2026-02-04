import { LinkedEntity, NOT_LINKED, getConfidenceLevel } from '../types';
import { Check, Ban } from 'lucide-react';

interface EntityTextProps {
  text: string;
  entities: LinkedEntity[];
  annotations: Record<string, string>;
  activeEntityKey: string | null;
  onEntityClick: (key: string) => void;
}

function getEntityKey(entity: LinkedEntity) {
  return `${entity.start}_${entity.end}_${entity.mention}`;
}

// Confidence-based coloring (more urgent = more attention-grabbing)
function getConfidenceStyles(score: number, isReviewed: boolean, isActive: boolean) {
  const confidence = getConfidenceLevel(score);

  if (isActive) {
    return 'bg-blue-100 border-blue-500 text-blue-900 ring-2 ring-blue-300';
  }

  if (isReviewed) {
    return 'bg-emerald-50 border-emerald-300 text-emerald-800';
  }

  // Unreviewed - color by confidence (low = red/urgent, high = green/OK)
  switch (confidence) {
    case 'low':
      return 'bg-rose-100 border-rose-400 text-rose-800 hover:bg-rose-150';
    case 'medium':
      return 'bg-amber-100 border-amber-400 text-amber-800 hover:bg-amber-150';
    case 'high':
      return 'bg-emerald-50 border-emerald-300 text-emerald-800 hover:bg-emerald-100';
  }
}

export function EntityText({
  text,
  entities,
  annotations,
  activeEntityKey,
  onEntityClick,
}: EntityTextProps) {
  // Build segments
  const segments: Array<{ type: 'text' | 'entity'; content: string; entity?: LinkedEntity }> = [];
  const sortedEntities = [...entities].sort((a, b) => a.start - b.start);

  let lastEnd = 0;
  for (const entity of sortedEntities) {
    if (entity.start > lastEnd) {
      segments.push({ type: 'text', content: text.slice(lastEnd, entity.start) });
    }
    segments.push({ type: 'entity', content: entity.mention, entity });
    lastEnd = entity.end;
  }
  if (lastEnd < text.length) {
    segments.push({ type: 'text', content: text.slice(lastEnd) });
  }

  return (
    <div className="text-lg leading-loose p-6 bg-white rounded-xl border border-slate-200 shadow-sm">
      {segments.map((segment, i) => {
        if (segment.type === 'text') {
          // Preserve whitespace and line breaks
          return <span key={i} className="whitespace-pre-wrap">{segment.content}</span>;
        }

        const entity = segment.entity!;
        const key = getEntityKey(entity);
        const isActive = activeEntityKey === key;
        const annotation = annotations[key];
        const isReviewed = !!annotation;
        const isNotLinked = annotation === NOT_LINKED;
        const score = entity.candidates[0]?.score ?? 0;

        if (isNotLinked) {
          return (
            <button
              key={i}
              onClick={() => onEntityClick(isActive ? '' : key)}
              className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded border bg-slate-100 border-slate-300 text-slate-500 line-through text-base font-medium transition-all hover:bg-slate-200"
            >
              {segment.content}
              <Ban className="w-3.5 h-3.5" />
            </button>
          );
        }

        const styles = getConfidenceStyles(score, isReviewed, isActive);

        return (
          <button
            key={i}
            onClick={() => onEntityClick(isActive ? '' : key)}
            className={`inline-flex items-center gap-1 px-1.5 py-0.5 rounded border text-base font-medium transition-all ${styles}`}
          >
            {segment.content}
            {isReviewed && <Check className="w-3.5 h-3.5 text-emerald-600" />}
            {!isReviewed && (
              <span className={`text-xs font-normal ${
                score >= 0.95 ? 'text-emerald-600' :
                score >= 0.88 ? 'text-amber-600' : 'text-rose-600'
              }`}>
                {(score * 100).toFixed(0)}%
              </span>
            )}
          </button>
        );
      })}
    </div>
  );
}
