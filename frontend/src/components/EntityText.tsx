import { LinkedEntity, NOT_LINKED, getUrgencyLevel, getConfidenceLevel, ColorMode } from '../types';
import { Check, Ban } from 'lucide-react';

interface EntityTextProps {
  text: string;
  entities: LinkedEntity[];
  annotations: Record<string, string>;
  activeEntityKey: string | null;
  onEntityClick: (key: string) => void;
  colorMode: ColorMode;
}

function getEntityKey(entity: LinkedEntity) {
  return `${entity.start}_${entity.end}_${entity.mention}`;
}

/**
 * Get highlight styles based on ambiguity level.
 *
 * The color indicates how "uncertain" the top prediction is due to similarly-scored
 * alternatives. It's NOT just about confidence - a 95% score can still be ambiguous
 * if other candidates also scored 94%.
 *
 * - High ambiguity (red): Multiple candidates with similar scores - needs review
 * - Medium ambiguity (amber): Some competing candidates - worth checking
 * - Low ambiguity (green): Clear winner among candidates - likely correct
 */
function getAmbiguityStyles(entity: LinkedEntity): string {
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
 * Get highlight styles based on confidence (raw score) level.
 *
 * The color indicates how confident the model is in the top prediction,
 * regardless of how close other candidates are.
 *
 * - Low confidence (red): Score < 88% - needs review
 * - Medium confidence (amber): Score 88-95% - worth checking
 * - High confidence (green): Score >= 95% - likely correct
 */
function getConfidenceStyles(entity: LinkedEntity): string {
  const topScore = entity.candidates[0]?.score ?? 0;
  const level = getConfidenceLevel(topScore);

  switch (level) {
    case 'low':
      return 'bg-rose-100 border-rose-400 text-rose-800 hover:bg-rose-200';
    case 'medium':
      return 'bg-amber-100 border-amber-400 text-amber-800 hover:bg-amber-200';
    case 'high':
      return 'bg-emerald-50 border-emerald-300 text-emerald-800 hover:bg-emerald-100';
  }
}

/**
 * Get styles based on color mode, review status, and active state.
 */
function getEntityStyles(entity: LinkedEntity, isReviewed: boolean, isActive: boolean, colorMode: ColorMode): string {
  if (isActive) {
    return 'bg-blue-100 border-blue-500 text-blue-900 ring-2 ring-blue-300';
  }

  if (isReviewed) {
    return 'bg-emerald-50 border-emerald-300 text-emerald-800';
  }

  return colorMode === 'ambiguity' ? getAmbiguityStyles(entity) : getConfidenceStyles(entity);
}

/**
 * Get text color for the confidence % badge based on the current color mode.
 */
function getScoreBadgeColor(entity: LinkedEntity, colorMode: ColorMode): string {
  if (colorMode === 'ambiguity') {
    const urgency = getUrgencyLevel(entity.candidates);
    switch (urgency) {
      case 'high':
        return 'text-rose-600';
      case 'medium':
        return 'text-amber-600';
      case 'low':
        return 'text-emerald-600';
    }
  } else {
    const topScore = entity.candidates[0]?.score ?? 0;
    const level = getConfidenceLevel(topScore);
    switch (level) {
      case 'low':
        return 'text-rose-600';
      case 'medium':
        return 'text-amber-600';
      case 'high':
        return 'text-emerald-600';
    }
  }
}

export function EntityText({
  text,
  entities,
  annotations,
  activeEntityKey,
  onEntityClick,
  colorMode,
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

        const styles = getEntityStyles(entity, isReviewed, isActive, colorMode);
        const topScore = entity.candidates[0]?.score ?? 0;
        const urgency = getUrgencyLevel(entity.candidates);

        // Build tooltip explaining the highlight color based on current mode
        const getTooltip = () => {
          if (colorMode === 'ambiguity') {
            const gapToNext = entity.candidates.length > 1
              ? ((entity.candidates[0].score - entity.candidates[1].score) * 100).toFixed(1)
              : 'N/A';
            switch (urgency) {
              case 'high':
                return `Ambiguity: High — Score ${(topScore * 100).toFixed(1)}%, gap to next: ${gapToNext}%`;
              case 'medium':
                return `Ambiguity: Medium — Score ${(topScore * 100).toFixed(1)}%, gap to next: ${gapToNext}%`;
              case 'low':
                return `Ambiguity: Low — Score ${(topScore * 100).toFixed(1)}%, gap to next: ${gapToNext}%`;
            }
          } else {
            const level = topScore >= 0.95 ? 'High' : topScore >= 0.88 ? 'Medium' : 'Low';
            return `Confidence: ${level} — Score ${(topScore * 100).toFixed(1)}%`;
          }
        };

        const tooltipText = isReviewed ? 'Reviewed' : getTooltip();

        return (
          <span key={i} className="relative inline-block group">
            <button
              onClick={() => onEntityClick(isActive ? '' : key)}
              className={`inline-flex items-center gap-1 px-1.5 py-0.5 rounded border text-base font-medium transition-all ${styles}`}
            >
              {segment.content}
              {isReviewed && <Check className="w-3.5 h-3.5 text-emerald-600" />}
              {!isReviewed && (
                <span className={`text-xs font-normal ${getScoreBadgeColor(entity, colorMode)}`}>
                  {(topScore * 100).toFixed(1)}%
                </span>
              )}
            </button>
            {/* Instant tooltip on hover */}
            <span className="absolute bottom-full left-1/2 -translate-x-1/2 mb-2 px-2 py-1 text-xs text-white bg-slate-800 rounded shadow-lg whitespace-nowrap opacity-0 invisible group-hover:opacity-100 group-hover:visible transition-opacity z-50 pointer-events-none">
              {tooltipText}
              <span className="absolute top-full left-1/2 -translate-x-1/2 border-4 border-transparent border-t-slate-800" />
            </span>
          </span>
        );
      })}
    </div>
  );
}
