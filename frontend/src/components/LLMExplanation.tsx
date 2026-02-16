import { useState } from 'react';
import { Sparkles, ChevronDown, ChevronUp, Loader2, AlertCircle, CheckCircle, HelpCircle, AlertTriangle, Settings, ThumbsUp } from 'lucide-react';
import { LinkedEntity, ExplanationVerdict } from '../types';
import { useAI } from '../contexts/AIContext';
import { analyzeEntity } from '../services/azureOpenAI';

interface LLMExplanationProps {
  entity: LinkedEntity;
  noteText: string;
  entityKey: string;
  onSelectConcept?: (conceptId: string) => void;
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

export function LLMExplanationPanel({ entity, noteText, entityKey, onSelectConcept }: LLMExplanationProps) {
  const { settings, openModal, getAnalysis, cacheAnalysis } = useAI();
  const [isLoading, setIsLoading] = useState(false);
  const [isExpanded, setIsExpanded] = useState(true);

  // Get cached explanation for this entity
  const explanation = getAnalysis(entityKey);

  const handleAnalyze = async () => {
    setIsLoading(true);

    const result = await analyzeEntity({
      entity,
      noteText,
      settings,
    });

    // Cache the result
    cacheAnalysis(entityKey, result);
    setIsLoading(false);
  };

  // Show compact state if not analyzed yet
  if (!explanation && !isLoading) {
    return (
      <div className="border border-indigo-200 rounded-lg bg-gradient-to-br from-indigo-50 to-white overflow-hidden">
        <div className="p-3 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Sparkles className="w-4 h-4 text-indigo-500" />
            <span className="font-medium text-slate-800 text-sm">AI Analysis</span>
          </div>
          <div className="flex items-center gap-2">
            {!settings.isConfigured && (
              <button
                onClick={openModal}
                className="flex items-center gap-1 px-2 py-1 text-xs text-slate-500 hover:text-slate-700 hover:bg-slate-100 rounded transition-colors"
                title="Configure AI settings"
              >
                <Settings className="w-3.5 h-3.5" />
                Configure
              </button>
            )}
            <button
              onClick={handleAnalyze}
              disabled={!settings.isConfigured}
              className="flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white bg-indigo-600 hover:bg-indigo-700 disabled:bg-slate-300 disabled:cursor-not-allowed rounded-lg transition-colors"
            >
              <Sparkles className="w-3.5 h-3.5" />
              Analyze
            </button>
          </div>
        </div>
        {!settings.isConfigured && (
          <div className="px-3 pb-3 text-xs text-slate-500">
            Click "Configure" to set up Azure OpenAI
          </div>
        )}
      </div>
    );
  }

  return (
    <div className="border border-indigo-200 rounded-lg bg-gradient-to-br from-indigo-50 to-white overflow-hidden">
      {/* Header */}
      <button
        onClick={() => setIsExpanded(!isExpanded)}
        className="w-full flex items-center justify-between p-3 hover:bg-indigo-50/50 transition-colors"
      >
        <div className="flex items-center gap-2">
          <Sparkles className="w-4 h-4 text-indigo-500" />
          <span className="font-medium text-slate-800 text-sm">AI Analysis</span>
          {!isLoading && explanation && !explanation.error && (
            <VerdictBadge verdict={explanation.verdict} />
          )}
        </div>
        <div className="flex items-center gap-2">
          {!isLoading && (
            <button
              onClick={(e) => {
                e.stopPropagation();
                handleAnalyze();
              }}
              className="px-2 py-1 text-xs text-indigo-600 hover:bg-indigo-100 rounded transition-colors"
            >
              Re-analyze
            </button>
          )}
          {isExpanded ? (
            <ChevronUp className="w-4 h-4 text-slate-400" />
          ) : (
            <ChevronDown className="w-4 h-4 text-slate-400" />
          )}
        </div>
      </button>

      {/* Content */}
      {isExpanded && (
        <div className="px-3 pb-3 border-t border-indigo-100">
          {isLoading && (
            <div className="flex items-center gap-2 py-4 text-sm text-slate-500">
              <Loader2 className="w-4 h-4 animate-spin text-indigo-500" />
              Analyzing with AI...
            </div>
          )}

          {explanation?.error && (
            <div className="py-3 text-sm text-slate-500 flex items-start gap-2">
              <AlertCircle className="w-4 h-4 text-rose-400 mt-0.5 flex-shrink-0" />
              <div>
                <p className="text-rose-600">{explanation.error}</p>
                {!settings.isConfigured && (
                  <button
                    onClick={openModal}
                    className="text-xs text-indigo-600 hover:underline mt-1"
                  >
                    Configure AI settings
                  </button>
                )}
              </div>
            </div>
          )}

          {!isLoading && explanation && !explanation.error && (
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

              {/* Recommendation: Not a medical concept */}
              {explanation.recommendedConceptId === '__NOT_LINKED__' && (
                <div className="bg-rose-50 border border-rose-200 rounded-lg p-2.5">
                  <div className="flex items-center justify-between gap-3">
                    <p className="text-sm text-rose-800">
                      <strong>AI suggests:</strong> Not a medical/SNOMED concept
                    </p>
                    {onSelectConcept && (
                      <button
                        onClick={() => onSelectConcept('__NOT_LINKED__')}
                        className="flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white bg-rose-600 hover:bg-rose-700 rounded-lg transition-colors flex-shrink-0"
                      >
                        <ThumbsUp className="w-3.5 h-3.5" />
                        Accept
                      </button>
                    )}
                  </div>
                </div>
              )}

              {/* Recommendation: None of the candidates match */}
              {explanation.recommendedConceptId === '__NONE_MATCH__' && (
                <div className="bg-amber-50 border border-amber-200 rounded-lg p-2.5">
                  <div className="flex items-center justify-between gap-3">
                    <p className="text-sm text-amber-800">
                      <strong>AI suggests:</strong> Correct concept not in candidates
                    </p>
                    {onSelectConcept && (
                      <button
                        onClick={() => onSelectConcept('__NONE_MATCH__')}
                        className="flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white bg-amber-600 hover:bg-amber-700 rounded-lg transition-colors flex-shrink-0"
                      >
                        <ThumbsUp className="w-3.5 h-3.5" />
                        Accept
                      </button>
                    )}
                  </div>
                </div>
              )}

              {/* Recommendation: Specific concept */}
              {explanation.recommendedConceptId &&
               explanation.recommendedConceptId !== '__NOT_LINKED__' &&
               explanation.recommendedConceptId !== '__NONE_MATCH__' && (
                <div className="bg-emerald-50 border border-emerald-200 rounded-lg p-2.5">
                  <div className="flex items-center justify-between gap-3">
                    <p className="text-sm text-emerald-800">
                      <strong>Recommended:</strong>{' '}
                      <span className="font-mono text-xs">{explanation.recommendedConceptId}</span>
                    </p>
                    {onSelectConcept && (
                      <button
                        onClick={() => onSelectConcept(explanation.recommendedConceptId!)}
                        className="flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white bg-emerald-600 hover:bg-emerald-700 rounded-lg transition-colors flex-shrink-0"
                      >
                        <ThumbsUp className="w-3.5 h-3.5" />
                        Accept
                      </button>
                    )}
                  </div>
                </div>
              )}

              {/* Accept top candidate if no specific recommendation */}
              {!explanation.recommendedConceptId && explanation.verdict === 'confident' && entity.candidates[0] && onSelectConcept && (
                <div className="bg-emerald-50 border border-emerald-200 rounded-lg p-2.5">
                  <div className="flex items-center justify-between gap-3">
                    <p className="text-sm text-emerald-800">
                      <strong>AI confirms top candidate:</strong>{' '}
                      <span className="font-mono text-xs">{entity.candidates[0].conceptId}</span>
                    </p>
                    <button
                      onClick={() => onSelectConcept(entity.candidates[0].conceptId)}
                      className="flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white bg-emerald-600 hover:bg-emerald-700 rounded-lg transition-colors flex-shrink-0"
                    >
                      <ThumbsUp className="w-3.5 h-3.5" />
                      Accept
                    </button>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
