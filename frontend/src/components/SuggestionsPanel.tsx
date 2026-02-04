import React from 'react';
import { Entity, Suggestion } from '../types';

interface SuggestionsPanelProps {
  entities: Entity[];
  onEntityClick: (entity: Entity) => void;
}

function SuggestionIcon({ type }: { type: Suggestion['type'] }) {
  switch (type) {
    case 'ambiguous':
      return (
        <span className="text-amber-500">
          <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z" />
          </svg>
        </span>
      );
    case 'vague':
      return (
        <span className="text-orange-500">
          <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M8.228 9c.549-1.165 2.03-2 3.772-2 2.21 0 4 1.343 4 3 0 1.4-1.278 2.575-3.006 2.907-.542.104-.994.54-.994 1.093m0 3h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
          </svg>
        </span>
      );
    case 'abbreviation':
      return (
        <span className="text-blue-500">
          <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M7 8h10M7 12h4m1 8l-4-4H5a2 2 0 01-2-2V6a2 2 0 012-2h14a2 2 0 012 2v8a2 2 0 01-2 2h-3l-4 4z" />
          </svg>
        </span>
      );
    case 'section_mismatch':
      return (
        <span className="text-purple-500">
          <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 17v-2m3 2v-4m3 4v-6m2 10H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z" />
          </svg>
        </span>
      );
  }
}

function SuggestionCard({
  entity,
  suggestion,
  onClick
}: {
  entity: Entity;
  suggestion: Suggestion;
  onClick: () => void;
}) {
  return (
    <button
      onClick={onClick}
      className="w-full text-left p-3 rounded-lg border border-gray-200 hover:border-gray-300 hover:bg-gray-50 transition-all"
    >
      <div className="flex items-start gap-3">
        <SuggestionIcon type={suggestion.type} />
        <div className="flex-1 min-w-0">
          <div className="flex items-center gap-2">
            <span className="font-medium text-gray-900 text-sm">
              "{entity.mention}"
            </span>
            <span className={`
              text-xs px-1.5 py-0.5 rounded capitalize
              ${suggestion.type === 'ambiguous' ? 'bg-amber-100 text-amber-700' : ''}
              ${suggestion.type === 'vague' ? 'bg-orange-100 text-orange-700' : ''}
              ${suggestion.type === 'abbreviation' ? 'bg-blue-100 text-blue-700' : ''}
              ${suggestion.type === 'section_mismatch' ? 'bg-purple-100 text-purple-700' : ''}
            `}>
              {suggestion.type.replace('_', ' ')}
            </span>
          </div>
          <p className="text-sm text-gray-600 mt-1">{suggestion.message}</p>
          {suggestion.action && (
            <p className="text-xs text-gray-500 mt-1 italic">{suggestion.action}</p>
          )}
          {suggestion.alternatives && suggestion.alternatives.length > 0 && (
            <div className="mt-2 flex flex-wrap gap-1">
              {suggestion.alternatives.slice(0, 3).map((alt, idx) => (
                <span
                  key={idx}
                  className="text-xs px-2 py-0.5 bg-gray-100 text-gray-600 rounded"
                >
                  {alt}
                </span>
              ))}
            </div>
          )}
        </div>
      </div>
    </button>
  );
}

export function SuggestionsPanel({ entities, onEntityClick }: SuggestionsPanelProps) {
  // Collect all entities with suggestions or ambiguity issues
  const entitiesWithIssues = entities.filter(
    e => e.suggestions.length > 0 || e.ambiguity.isAmbiguous || e.ambiguity.confidence === 'low'
  );

  // Sort by severity: low confidence first, then ambiguous, then suggestions
  const sortedEntities = [...entitiesWithIssues].sort((a, b) => {
    const aScore =
      (a.ambiguity.confidence === 'low' ? 100 : 0) +
      (a.ambiguity.isAmbiguous ? 50 : 0) +
      a.suggestions.length * 10;
    const bScore =
      (b.ambiguity.confidence === 'low' ? 100 : 0) +
      (b.ambiguity.isAmbiguous ? 50 : 0) +
      b.suggestions.length * 10;
    return bScore - aScore;
  });

  // Summary counts
  const ambiguousCount = entities.filter(e => e.ambiguity.isAmbiguous).length;
  const lowConfCount = entities.filter(e => e.ambiguity.confidence === 'low').length;
  const suggestionCount = entities.reduce((acc, e) => acc + e.suggestions.length, 0);
  const confirmedCount = entities.filter(e => e.userSelection?.confirmed).length;

  return (
    <div className="bg-white rounded-lg border border-gray-200 h-full flex flex-col">
      {/* Header */}
      <div className="p-4 border-b border-gray-200">
        <h3 className="text-lg font-semibold text-gray-900">Suggestions & Warnings</h3>
        <p className="text-sm text-gray-500 mt-1">
          Review items that may need attention
        </p>

        {/* Summary badges */}
        <div className="mt-3 flex flex-wrap gap-2">
          {ambiguousCount > 0 && (
            <span className="inline-flex items-center px-2 py-1 rounded text-xs font-medium bg-amber-100 text-amber-800">
              {ambiguousCount} ambiguous
            </span>
          )}
          {lowConfCount > 0 && (
            <span className="inline-flex items-center px-2 py-1 rounded text-xs font-medium bg-red-100 text-red-800">
              {lowConfCount} low confidence
            </span>
          )}
          {suggestionCount > 0 && (
            <span className="inline-flex items-center px-2 py-1 rounded text-xs font-medium bg-blue-100 text-blue-800">
              {suggestionCount} suggestions
            </span>
          )}
          {confirmedCount > 0 && (
            <span className="inline-flex items-center px-2 py-1 rounded text-xs font-medium bg-green-100 text-green-800">
              {confirmedCount} confirmed
            </span>
          )}
        </div>
      </div>

      {/* Content */}
      <div className="flex-1 overflow-auto p-4">
        {sortedEntities.length === 0 ? (
          <div className="text-center text-gray-500 py-8">
            <svg className="w-12 h-12 mx-auto mb-3 text-green-300" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z" />
            </svg>
            <p className="font-medium text-green-600">All clear!</p>
            <p className="text-sm mt-1">No issues detected with current entities</p>
          </div>
        ) : (
          <div className="space-y-3">
            {sortedEntities.map(entity => (
              <div key={entity.id}>
                {/* Show ambiguity as a suggestion if no explicit suggestions */}
                {entity.ambiguity.isAmbiguous && entity.suggestions.length === 0 && (
                  <SuggestionCard
                    entity={entity}
                    suggestion={{
                      type: 'ambiguous',
                      message: entity.ambiguity.reasons.join('. ') || 'Multiple concepts match this term equally well',
                      action: 'Review candidates and select the correct concept'
                    }}
                    onClick={() => onEntityClick(entity)}
                  />
                )}

                {/* Show low confidence as a warning */}
                {entity.ambiguity.confidence === 'low' && !entity.ambiguity.isAmbiguous && entity.suggestions.length === 0 && (
                  <SuggestionCard
                    entity={entity}
                    suggestion={{
                      type: 'vague',
                      message: `Low linking confidence (${(entity.linking.topScore * 100).toFixed(0)}%)`,
                      action: 'Consider using more specific wording'
                    }}
                    onClick={() => onEntityClick(entity)}
                  />
                )}

                {/* Show actual suggestions */}
                {entity.suggestions.map((suggestion, idx) => (
                  <SuggestionCard
                    key={`${entity.id}-${idx}`}
                    entity={entity}
                    suggestion={suggestion}
                    onClick={() => onEntityClick(entity)}
                  />
                ))}
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Progress footer */}
      {entities.length > 0 && (
        <div className="p-4 border-t border-gray-200 bg-gray-50">
          <div className="flex items-center justify-between text-sm">
            <span className="text-gray-600">
              Progress: {confirmedCount} / {entities.length} confirmed
            </span>
            <div className="w-32 h-2 bg-gray-200 rounded-full overflow-hidden">
              <div
                className="h-full bg-green-500 transition-all duration-300"
                style={{ width: `${entities.length > 0 ? (confirmedCount / entities.length) * 100 : 0}%` }}
              />
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
