import { AlertTriangle, AlertCircle, CheckCircle2, ChevronDown, ChevronUp } from 'lucide-react';
import { useState } from 'react';
import { LinkedEntity, NOT_LINKED, getSuggestions, getConfidenceLevel, isAmbiguous } from '../types';

interface SuggestionsPanelProps {
  entities: LinkedEntity[];
  annotations: Record<string, string>;
  onEntityClick: (entityKey: string) => void;
  getEntityKey: (entity: LinkedEntity) => string;
}

function SuggestionIcon({ type }: { type: 'ambiguous' | 'low_confidence' | 'close_scores' }) {
  switch (type) {
    case 'ambiguous':
      return <AlertTriangle className="w-4 h-4 text-amber-500" />;
    case 'low_confidence':
      return <AlertCircle className="w-4 h-4 text-rose-500" />;
    case 'close_scores':
      return <AlertTriangle className="w-4 h-4 text-orange-500" />;
  }
}

export function SuggestionsPanel({
  entities,
  annotations,
  onEntityClick,
  getEntityKey,
}: SuggestionsPanelProps) {
  const [isExpanded, setIsExpanded] = useState(true);

  // Categorize entities
  const entitiesWithIssues: Array<{
    entity: LinkedEntity;
    key: string;
    suggestions: ReturnType<typeof getSuggestions>;
    isReviewed: boolean;
    isNotLinked: boolean;
  }> = [];

  entities.forEach(entity => {
    const key = getEntityKey(entity);
    const annotation = annotations[key];
    const isReviewed = !!annotation;
    const isNotLinked = annotation === NOT_LINKED;
    const suggestions = getSuggestions(entity);

    // Include if has suggestions and not yet reviewed
    if ((suggestions.length > 0 || isAmbiguous(entity.candidates)) && !isReviewed) {
      entitiesWithIssues.push({
        entity,
        key,
        suggestions,
        isReviewed,
        isNotLinked,
      });
    }
  });

  // Sort by severity (low confidence first, then ambiguous)
  entitiesWithIssues.sort((a, b) => {
    const aScore = a.entity.candidates[0]?.score ?? 0;
    const bScore = b.entity.candidates[0]?.score ?? 0;
    return aScore - bScore;
  });

  // Summary counts
  const reviewedCount = Object.keys(annotations).length;
  const totalCount = entities.length;
  const ambiguousCount = entities.filter(e => isAmbiguous(e.candidates)).length;
  const lowConfCount = entities.filter(e => getConfidenceLevel(e.candidates[0]?.score ?? 0) === 'low').length;
  const notLinkedCount = Object.values(annotations).filter(a => a === NOT_LINKED).length;

  return (
    <div className="bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden">
      {/* Header */}
      <button
        onClick={() => setIsExpanded(!isExpanded)}
        className="w-full flex items-center justify-between px-4 py-3 hover:bg-slate-50 transition-colors"
      >
        <div className="flex items-center gap-2">
          <AlertTriangle className="w-5 h-5 text-amber-500" />
          <span className="font-semibold text-slate-800">Needs Attention</span>
          {entitiesWithIssues.length > 0 && (
            <span className="px-2 py-0.5 text-xs font-medium bg-amber-100 text-amber-700 rounded-full">
              {entitiesWithIssues.length}
            </span>
          )}
        </div>
        {isExpanded ? (
          <ChevronUp className="w-4 h-4 text-slate-400" />
        ) : (
          <ChevronDown className="w-4 h-4 text-slate-400" />
        )}
      </button>

      {isExpanded && (
        <>
          {/* Summary badges */}
          <div className="px-4 pb-3 flex flex-wrap gap-2">
            {ambiguousCount > 0 && (
              <span className="inline-flex items-center gap-1 px-2 py-1 rounded text-xs font-medium bg-amber-50 text-amber-700 border border-amber-200">
                <AlertTriangle className="w-3 h-3" />
                {ambiguousCount} ambiguous
              </span>
            )}
            {lowConfCount > 0 && (
              <span className="inline-flex items-center gap-1 px-2 py-1 rounded text-xs font-medium bg-rose-50 text-rose-700 border border-rose-200">
                <AlertCircle className="w-3 h-3" />
                {lowConfCount} low confidence
              </span>
            )}
            {notLinkedCount > 0 && (
              <span className="inline-flex items-center gap-1 px-2 py-1 rounded text-xs font-medium bg-slate-100 text-slate-600 border border-slate-200">
                {notLinkedCount} not linked
              </span>
            )}
            <span className="inline-flex items-center gap-1 px-2 py-1 rounded text-xs font-medium bg-emerald-50 text-emerald-700 border border-emerald-200">
              <CheckCircle2 className="w-3 h-3" />
              {reviewedCount}/{totalCount} reviewed
            </span>
          </div>

          {/* Issues list */}
          <div className="border-t border-slate-100 max-h-64 overflow-y-auto">
            {entitiesWithIssues.length === 0 ? (
              <div className="px-4 py-6 text-center">
                <CheckCircle2 className="w-8 h-8 text-emerald-400 mx-auto mb-2" />
                <p className="text-sm font-medium text-emerald-600">All clear!</p>
                <p className="text-xs text-slate-500 mt-1">No issues need attention</p>
              </div>
            ) : (
              <div className="divide-y divide-slate-100">
                {entitiesWithIssues.map(({ entity, key, suggestions }) => (
                  <button
                    key={key}
                    onClick={() => onEntityClick(key)}
                    className="w-full text-left px-4 py-3 hover:bg-slate-50 transition-colors"
                  >
                    <div className="flex items-start gap-3">
                      <div className="flex-shrink-0 mt-0.5">
                        {suggestions[0] ? (
                          <SuggestionIcon type={suggestions[0].type} />
                        ) : (
                          <AlertTriangle className="w-4 h-4 text-amber-500" />
                        )}
                      </div>
                      <div className="flex-1 min-w-0">
                        <div className="flex items-center gap-2">
                          <span className="font-medium text-slate-800 text-sm truncate">
                            "{entity.mention}"
                          </span>
                          <span className="text-xs text-slate-400">
                            {(entity.candidates[0]?.score * 100).toFixed(0)}%
                          </span>
                        </div>
                        {suggestions[0] && (
                          <p className="text-xs text-slate-500 mt-0.5">
                            {suggestions[0].message}
                          </p>
                        )}
                      </div>
                    </div>
                  </button>
                ))}
              </div>
            )}
          </div>

          {/* Progress bar */}
          <div className="px-4 py-3 bg-slate-50 border-t border-slate-100">
            <div className="flex items-center justify-between text-xs text-slate-500 mb-1">
              <span>Review progress</span>
              <span>{Math.round((reviewedCount / Math.max(totalCount, 1)) * 100)}%</span>
            </div>
            <div className="h-1.5 bg-slate-200 rounded-full overflow-hidden">
              <div
                className="h-full bg-emerald-500 transition-all duration-300"
                style={{ width: `${(reviewedCount / Math.max(totalCount, 1)) * 100}%` }}
              />
            </div>
          </div>
        </>
      )}
    </div>
  );
}
