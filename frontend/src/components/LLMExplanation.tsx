import { useState, useEffect } from 'react';
import { Lightbulb, ChevronDown, ChevronUp, Loader2, AlertCircle, CheckCircle, HelpCircle, AlertTriangle } from 'lucide-react';
import { LinkedEntity, LLMExplanation as LLMExplanationType, ExplanationVerdict } from '../types';
import { getExplanation } from '../services/api';

interface LLMExplanationProps {
  entity: LinkedEntity;
  noteText: string;
  entityKey: string;
}

function VerdictBadge({ verdict }: { verdict: ExplanationVerdict }) {
  const config = {
    confident: {
      bg: 'bg-emerald-100',
      text: 'text-emerald-800',
      border: 'border-emerald-200',
      icon: <CheckCircle className="w-3.5 h-3.5" />,
      label: 'Confident',
    },
    likely: {
      bg: 'bg-blue-100',
      text: 'text-blue-800',
      border: 'border-blue-200',
      icon: <CheckCircle className="w-3.5 h-3.5" />,
      label: 'Likely',
    },
    ambiguous: {
      bg: 'bg-amber-100',
      text: 'text-amber-800',
      border: 'border-amber-200',
      icon: <HelpCircle className="w-3.5 h-3.5" />,
      label: 'Ambiguous',
    },
    uncertain: {
      bg: 'bg-rose-100',
      text: 'text-rose-800',
      border: 'border-rose-200',
      icon: <AlertTriangle className="w-3.5 h-3.5" />,
      label: 'Uncertain',
    },
  };

  const c = config[verdict];

  return (
    <span className={`inline-flex items-center gap-1 px-2 py-0.5 text-xs font-medium rounded border ${c.bg} ${c.text} ${c.border}`}>
      {c.icon}
      {c.label}
    </span>
  );
}

export function LLMExplanationPanel({ entity, noteText, entityKey }: LLMExplanationProps) {
  const [explanation, setExplanation] = useState<LLMExplanationType | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [isExpanded, setIsExpanded] = useState(true);

  useEffect(() => {
    let cancelled = false;

    async function fetchExplanation() {
      setIsLoading(true);
      setError(null);
      setExplanation(null);

      try {
        // Extract context around the mention
        const contextStart = Math.max(0, entity.start - 150);
        const contextEnd = Math.min(noteText.length, entity.end + 150);
        const context = noteText.slice(contextStart, contextEnd);

        const result = await getExplanation({
          mention: entity.mention,
          context,
          entityType: entity.entityType,
          candidates: entity.candidates.slice(0, 5), // Top 5 candidates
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
  }, [entityKey, entity.mention, noteText]);

  return (
    <div className="border border-indigo-200 rounded-lg bg-gradient-to-br from-indigo-50 to-white overflow-hidden">
      {/* Header */}
      <button
        onClick={() => setIsExpanded(!isExpanded)}
        className="w-full flex items-center justify-between p-3 hover:bg-indigo-50/50 transition-colors"
      >
        <div className="flex items-center gap-2">
          <Lightbulb className="w-4 h-4 text-indigo-500" />
          <span className="font-medium text-slate-800 text-sm">AI Analysis</span>
          {!isLoading && explanation && (
            <VerdictBadge verdict={explanation.verdict} />
          )}
        </div>
        {isExpanded ? (
          <ChevronUp className="w-4 h-4 text-slate-400" />
        ) : (
          <ChevronDown className="w-4 h-4 text-slate-400" />
        )}
      </button>

      {/* Content */}
      {isExpanded && (
        <div className="px-3 pb-3 border-t border-indigo-100">
          {isLoading && (
            <div className="flex items-center gap-2 py-4 text-sm text-slate-500">
              <Loader2 className="w-4 h-4 animate-spin text-indigo-500" />
              Analyzing...
            </div>
          )}

          {error && (
            <div className="py-3 text-sm text-slate-500 flex items-start gap-2">
              <AlertCircle className="w-4 h-4 text-slate-400 mt-0.5 flex-shrink-0" />
              <div>
                <p className="text-slate-600">AI explanation not available</p>
                <p className="text-xs text-slate-400 mt-1">
                  Add /api/v1/explain endpoint to enable AI analysis
                </p>
              </div>
            </div>
          )}

          {!isLoading && !error && explanation && (
            <div className="space-y-3 pt-3">
              {/* Reasoning */}
              <p className="text-sm text-slate-700 leading-relaxed">
                {explanation.reasoning}
              </p>

              {/* Key Factors */}
              {explanation.keyFactors.length > 0 && (
                <div>
                  <h5 className="text-xs font-medium text-slate-500 uppercase tracking-wide mb-1">
                    Key Factors
                  </h5>
                  <ul className="space-y-1">
                    {explanation.keyFactors.map((factor, idx) => (
                      <li key={idx} className="flex items-start gap-2 text-sm text-slate-600">
                        <span className="text-indigo-400 mt-1">•</span>
                        {factor}
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              {/* Ambiguity Note */}
              {explanation.ambiguityNote && (
                <div className="bg-amber-50 border border-amber-200 rounded-lg p-2.5">
                  <div className="flex items-start gap-2">
                    <AlertTriangle className="w-4 h-4 text-amber-500 mt-0.5 flex-shrink-0" />
                    <p className="text-sm text-amber-800">
                      {explanation.ambiguityNote}
                    </p>
                  </div>
                </div>
              )}

              {/* Alternative Considerations */}
              {explanation.alternativeConsiderations && explanation.alternativeConsiderations.length > 0 && (
                <div>
                  <h5 className="text-xs font-medium text-slate-500 uppercase tracking-wide mb-1">
                    Alternatives to Consider
                  </h5>
                  <ul className="space-y-1">
                    {explanation.alternativeConsiderations.map((alt, idx) => (
                      <li key={idx} className="text-sm text-slate-600">
                        <span className="font-mono text-xs text-slate-400">{alt.conceptId}</span>
                        <span className="mx-1">—</span>
                        {alt.reason}
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              {/* Recommendation */}
              {explanation.recommendedConceptId && (
                <div className="bg-emerald-50 border border-emerald-200 rounded-lg p-2.5">
                  <p className="text-sm text-emerald-800">
                    <strong>Recommended:</strong> Select concept{' '}
                    <span className="font-mono text-xs">{explanation.recommendedConceptId}</span>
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
