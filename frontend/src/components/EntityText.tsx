import { LinkedEntity, NOT_LINKED, getUrgencyLevel } from '../types';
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

/**
 * Get styles based on urgency level (combines confidence + score similarity).
 * - High urgency (red): Low confidence AND/OR similar competing scores
 * - Medium urgency (amber): Some uncertainty worth reviewing
 * - Low urgency (green): High confidence with clear winner
 */
function getUrgencyStyles(entity: LinkedEntity, isReviewed: boolean, isActive: boolean): string {
  if (isActive) {
    return 'bg-blue-100 border-blue-500 text-blue-900 ring-2 ring-blue-300';
  }

  if (isReviewed) {
    return 'bg-emerald-50 border-emerald-300 text-emerald-800';
  }

  // Use the combined urgency level for unreviewed entities
  const urgency = getUrgencyLevel(entity.candidates);

  switch (urgency) {
    case 'high':
      return 'bg-rose-100 border-rose-400 text-rose-800 hover:bg-rose-200';
    case 'medium':
      return 'bg-amber-100 border-amber-400 text-amber-800 hover:bg-amber-200';
    case 'low':
      return 'bg-emerald-50 border-emerald-300 text-emerald-800 hover:bg-emerald-100';
  }
}

/**
 * Get the color for the ambiguity score badge.
 */
function getScoreBadgeColor(entity: LinkedEntity): string {
  const urgency = getUrgencyLevel(entity.candidates);

  switch (urgency) {
    case 'high':
      return 'text-rose-600';
    case 'medium':
      return 'text-amber-600';
    case 'low':
      return 'text-emerald-600';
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

        const styles = getUrgencyStyles(entity, isReviewed, isActive);
        const topScore = entity.candidates[0]?.score ?? 0;

        return (
          <button
            key={i}
            onClick={() => onEntityClick(isActive ? '' : key)}
            className={`inline-flex items-center gap-1 px-1.5 py-0.5 rounded border text-base font-medium transition-all ${styles}`}
          >
            {segment.content}
            {isReviewed && <Check className="w-3.5 h-3.5 text-emerald-600" />}
            {!isReviewed && (
              <span className={`text-xs font-normal ${getScoreBadgeColor(entity)}`}>
                {(topScore * 100).toFixed(0)}%
              </span>
            )}
          </button>
        );
      })}
    </div>
  );
}
