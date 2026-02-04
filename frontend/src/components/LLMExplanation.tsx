import { useState, useEffect } from 'react';
import type { Entity, LLMExplanation as LLMExplanationType } from '../types';
import { getExplanation } from '../services/api';

interface LLMExplanationProps {
  entity: Entity;
  noteText: string;
}

function VerdictBadge({ verdict }: { verdict: LLMExplanationType['verdict'] }) {
  const styles = {
    confident: 'bg-green-100 text-green-800 border-green-200',
    likely: 'bg-blue-100 text-blue-800 border-blue-200',
    ambiguous: 'bg-amber-100 text-amber-800 border-amber-200',
    uncertain: 'bg-red-100 text-red-800 border-red-200'
  };

  const icons = {
    confident: (
      <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M5 13l4 4L19 7" />
      </svg>
    ),
    likely: (
      <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z" />
      </svg>
    ),
    ambiguous: (
      <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M8.228 9c.549-1.165 2.03-2 3.772-2 2.21 0 4 1.343 4 3 0 1.4-1.278 2.575-3.006 2.907-.542.104-.994.54-.994 1.093m0 3h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
      </svg>
    ),
    uncertain: (
      <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z" />
      </svg>
    )
  };

  const labels = {
    confident: 'Confident',
    likely: 'Likely',
    ambiguous: 'Ambiguous',
    uncertain: 'Uncertain'
  };

  return (
    <span className={`inline-flex items-center gap-1 px-2 py-1 text-xs font-medium rounded border ${styles[verdict]}`}>
      {icons[verdict]}
      {labels[verdict]}
    </span>
  );
}

export function LLMExplanationPanel({ entity, noteText }: LLMExplanationProps) {
  const [explanation, setExplanation] = useState<LLMExplanationType | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [isExpanded, setIsExpanded] = useState(true);

  useEffect(() => {
    let cancelled = false;

    async function fetchExplanation() {
      setIsLoading(true);
      setError(null);

      try {
        // Extract context around the mention
        const contextStart = Math.max(0, entity.start - 100);
        const contextEnd = Math.min(noteText.length, entity.end + 100);
        const context = noteText.slice(contextStart, contextEnd);

        const result = await getExplanation({
          mention: entity.mention,
          context,
          section: entity.section,
          entityType: entity.entityType,
          candidates: entity.linking.candidates
        });

        if (!cancelled) {
          setExplanation(result);
        }
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : 'Failed to get explanation');
        }
      } finally {
        if (!cancelled) {
          setIsLoading(false);
        }
      }
    }

    fetchExplanation();

    return () => {
      cancelled = true;
    };
  }, [entity.id, entity.mention, entity.linking.candidates, noteText]);

  return (
    <div className="border border-gray-200 rounded-lg bg-gradient-to-br from-indigo-50 to-white overflow-hidden">
      {/* Header */}
      <button
        onClick={() => setIsExpanded(!isExpanded)}
        className="w-full flex items-center justify-between p-3 hover:bg-indigo-50/50 transition-colors"
      >
        <div className="flex items-center gap-2">
          <svg className="w-5 h-5 text-indigo-600" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9.663 17h4.673M12 3v1m6.364 1.636l-.707.707M21 12h-1M4 12H3m3.343-5.657l-.707-.707m2.828 9.9a5 5 0 117.072 0l-.548.547A3.374 3.374 0 0014 18.469V19a2 2 0 11-4 0v-.531c0-.895-.356-1.754-.988-2.386l-.548-.547z" />
          </svg>
          <span className="font-medium text-gray-900 text-sm">AI Analysis</span>
          {!isLoading && explanation && (
            <VerdictBadge verdict={explanation.verdict} />
          )}
        </div>
        <svg
          className={`w-4 h-4 text-gray-500 transition-transform ${isExpanded ? 'rotate-180' : ''}`}
          fill="none"
          stroke="currentColor"
          viewBox="0 0 24 24"
        >
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 9l-7 7-7-7" />
        </svg>
      </button>

      {/* Content */}
      {isExpanded && (
        <div className="px-3 pb-3 border-t border-gray-100">
          {isLoading && (
            <div className="flex items-center gap-2 py-4 text-sm text-gray-500">
              <svg className="animate-spin h-4 w-4 text-indigo-600" viewBox="0 0 24 24">
                <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" fill="none" />
                <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z" />
              </svg>
              Analyzing...
            </div>
          )}

          {error && (
            <div className="py-2 text-sm text-red-600">
              {error}
            </div>
          )}

          {!isLoading && explanation && (
            <div className="space-y-3 pt-3">
              {/* Reasoning */}
              <div>
                <p className="text-sm text-gray-700 leading-relaxed">
                  {explanation.reasoning}
                </p>
              </div>

              {/* Key Factors */}
              {explanation.keyFactors.length > 0 && (
                <div>
                  <h5 className="text-xs font-medium text-gray-500 uppercase tracking-wide mb-1">
                    Key Factors
                  </h5>
                  <ul className="space-y-1">
                    {explanation.keyFactors.map((factor, idx) => (
                      <li key={idx} className="flex items-start gap-2 text-sm text-gray-600">
                        <span className="text-indigo-400 mt-1">•</span>
                        {factor}
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              {/* Ambiguity Note */}
              {explanation.ambiguityNote && (
                <div className="bg-amber-50 border border-amber-200 rounded-lg p-3">
                  <div className="flex items-start gap-2">
                    <svg className="w-4 h-4 text-amber-600 mt-0.5 flex-shrink-0" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M13 16h-1v-4h-1m1-4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
                    </svg>
                    <p className="text-sm text-amber-800">
                      <strong>Suggestion:</strong> {explanation.ambiguityNote}
                    </p>
                  </div>
                </div>
              )}

              {/* Alternative Considerations */}
              {explanation.alternativeConsiderations && explanation.alternativeConsiderations.length > 0 && (
                <div>
                  <h5 className="text-xs font-medium text-gray-500 uppercase tracking-wide mb-1">
                    Alternatives to Consider
                  </h5>
                  <ul className="space-y-1">
                    {explanation.alternativeConsiderations.map((alt, idx) => (
                      <li key={idx} className="text-sm text-gray-600">
                        <span className="font-mono text-xs text-gray-400">{alt.conceptId}</span>
                        <span className="mx-1">—</span>
                        {alt.reason}
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              {/* Recommendation */}
              {explanation.recommendedConceptId && (
                <div className="bg-green-50 border border-green-200 rounded-lg p-2">
                  <p className="text-sm text-green-800">
                    <strong>Recommended:</strong> Select concept{' '}
                    <span className="font-mono">{explanation.recommendedConceptId}</span>
                  </p>
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
