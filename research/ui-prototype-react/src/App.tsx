import { useState, useCallback, useEffect } from 'react';
import { LinkedEntity, EntityLinkingResponse } from './types';
import { linkEntities, EXAMPLE_TEXTS } from './services/mockService';
import { EntityText } from './components/EntityText';
import { SettingsBar } from './components/SettingsBar';
import { ProgressBar } from './components/ProgressBar';
import { ConceptGraph } from './components/ConceptGraph';
import { Loader2, Search, Activity, Download, CheckCheck } from 'lucide-react';

function App() {
  const [inputText, setInputText] = useState(EXAMPLE_TEXTS[0]);
  const [result, setResult] = useState<EntityLinkingResponse | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [annotations, setAnnotations] = useState<Record<string, string>>({});
  const [topK, setTopK] = useState(5);
  const [threshold, setThreshold] = useState(0.5);
  const [activeEntityKey, setActiveEntityKey] = useState<string | null>(null);
  const [showInput, setShowInput] = useState(true);
  const [graphConceptId, setGraphConceptId] = useState<string | null>(null);

  const getEntityKey = (entity: LinkedEntity) =>
    `${entity.start}_${entity.end}_${entity.mention}`;

  // Sort entities by confidence (lowest first for review efficiency)
  const sortedEntities = result?.entities
    ? [...result.entities].sort((a, b) => {
        const aScore = a.candidates[0]?.score ?? 0;
        const bScore = b.candidates[0]?.score ?? 0;
        return aScore - bScore;
      })
    : [];

  // Find next unreviewed entity
  const findNextUnreviewed = useCallback((currentKey: string | null) => {
    if (!result) return null;
    const currentIdx = sortedEntities.findIndex(e => getEntityKey(e) === currentKey);
    for (let i = currentIdx + 1; i < sortedEntities.length; i++) {
      const key = getEntityKey(sortedEntities[i]);
      if (!annotations[key]) return key;
    }
    // Wrap around
    for (let i = 0; i < currentIdx; i++) {
      const key = getEntityKey(sortedEntities[i]);
      if (!annotations[key]) return key;
    }
    return null;
  }, [result, sortedEntities, annotations]);

  const handleProcess = useCallback(async () => {
    setIsLoading(true);
    setActiveEntityKey(null);
    setAnnotations({});
    setShowInput(false);
    setGraphConceptId(null);

    try {
      const response = await linkEntities(inputText, topK, threshold);
      setResult(response);
      // Auto-select first low-confidence entity
      if (response.entities.length > 0) {
        const sorted = [...response.entities].sort((a, b) =>
          (a.candidates[0]?.score ?? 0) - (b.candidates[0]?.score ?? 0)
        );
        setActiveEntityKey(getEntityKey(sorted[0]));
      }
    } catch (error) {
      console.error('Error processing text:', error);
    } finally {
      setIsLoading(false);
    }
  }, [inputText, topK, threshold]);

  const handleConceptSelect = useCallback((entityKey: string, conceptId: string) => {
    setAnnotations(prev => ({ ...prev, [entityKey]: conceptId }));
    // Auto-advance to next unreviewed
    const next = findNextUnreviewed(entityKey);
    if (next) {
      setTimeout(() => setActiveEntityKey(next), 150);
    } else {
      setActiveEntityKey(null);
    }
  }, [findNextUnreviewed]);

  const handleAcceptAll = useCallback(() => {
    if (!result) return;
    const newAnnotations: Record<string, string> = {};
    result.entities.forEach(entity => {
      const key = getEntityKey(entity);
      if (!annotations[key] && entity.candidates[0]) {
        newAnnotations[key] = entity.candidates[0].conceptId;
      }
    });
    setAnnotations(prev => ({ ...prev, ...newAnnotations }));
    setActiveEntityKey(null);
  }, [result, annotations]);

  const handleExport = useCallback(() => {
    if (!result) return;
    const exportData = {
      text: result.text,
      entities: result.entities.map(entity => {
        const key = getEntityKey(entity);
        const selectedId = annotations[key] || entity.candidates[0]?.conceptId;
        const selected = entity.candidates.find(c => c.conceptId === selectedId);
        return {
          mention: entity.mention,
          start: entity.start,
          end: entity.end,
          entityType: entity.entityType,
          concept: selected ? {
            conceptId: selected.conceptId,
            term: selected.term,
            fsn: selected.fsn,
          } : null,
          reviewed: key in annotations,
        };
      }),
    };
    const blob = new Blob([JSON.stringify(exportData, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'annotations.json';
    a.click();
    URL.revokeObjectURL(url);
  }, [result, annotations]);

  const handleViewHierarchy = useCallback((conceptId: string) => {
    setGraphConceptId(conceptId);
  }, []);

  // Keyboard navigation
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (!result || !activeEntityKey) return;

      if (e.key === 'Tab') {
        e.preventDefault();
        const entities = result.entities;
        const currentIdx = entities.findIndex(ent => getEntityKey(ent) === activeEntityKey);
        const nextIdx = e.shiftKey
          ? (currentIdx - 1 + entities.length) % entities.length
          : (currentIdx + 1) % entities.length;
        setActiveEntityKey(getEntityKey(entities[nextIdx]));
      }

      if (e.key === 'Escape') {
        if (graphConceptId) {
          setGraphConceptId(null);
        } else {
          setActiveEntityKey(null);
        }
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [result, activeEntityKey, graphConceptId]);

  const reviewedCount = Object.keys(annotations).length;
  const totalCount = result?.entities.length ?? 0;

  return (
    <div className="min-h-screen bg-slate-50">
      {/* Header */}
      <header className="bg-white border-b border-slate-200 sticky top-0 z-40">
        <div className="max-w-5xl mx-auto px-6 py-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-3">
              <Activity className="w-6 h-6 text-blue-600" />
              <h1 className="text-lg font-semibold text-slate-800">
                SNOMED Entity Linker
              </h1>
            </div>

            {result && (
              <div className="flex items-center gap-3">
                <ProgressBar reviewed={reviewedCount} total={totalCount} />

                <button
                  onClick={handleAcceptAll}
                  disabled={reviewedCount === totalCount}
                  className="flex items-center gap-1.5 px-3 py-1.5 text-sm font-medium text-emerald-700 bg-emerald-50 hover:bg-emerald-100 disabled:opacity-50 disabled:cursor-not-allowed rounded-lg transition-colors"
                >
                  <CheckCheck className="w-4 h-4" />
                  Accept All
                </button>

                <button
                  onClick={handleExport}
                  className="flex items-center gap-1.5 px-3 py-1.5 text-sm font-medium text-blue-700 bg-blue-50 hover:bg-blue-100 rounded-lg transition-colors"
                >
                  <Download className="w-4 h-4" />
                  Export
                </button>
              </div>
            )}
          </div>
        </div>
      </header>

      <main className={`max-w-5xl mx-auto px-6 py-8 transition-all ${graphConceptId ? 'mr-[700px]' : ''}`}>
        {/* Settings Bar */}
        <SettingsBar
          topK={topK}
          setTopK={setTopK}
          threshold={threshold}
          setThreshold={setThreshold}
          examples={EXAMPLE_TEXTS}
          onExampleSelect={(text) => {
            setInputText(text);
            setResult(null);
            setShowInput(true);
            setGraphConceptId(null);
          }}
        />

        {/* Input Area */}
        {showInput && (
          <div className="mt-6 bg-white rounded-xl shadow-sm border border-slate-200 p-6">
            <textarea
              value={inputText}
              onChange={(e) => setInputText(e.target.value)}
              placeholder="Enter clinical text..."
              className="w-full h-32 p-4 text-lg border border-slate-200 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-transparent resize-none"
              autoFocus
            />
            <button
              onClick={handleProcess}
              disabled={isLoading || !inputText.trim()}
              className="mt-4 w-full bg-blue-600 hover:bg-blue-700 disabled:bg-slate-300 text-white font-medium py-3 rounded-lg transition-colors flex items-center justify-center gap-2"
            >
              {isLoading ? (
                <>
                  <Loader2 className="w-5 h-5 animate-spin" />
                  Processing...
                </>
              ) : (
                <>
                  <Search className="w-5 h-5" />
                  Extract Entities
                </>
              )}
            </button>
          </div>
        )}

        {/* Results */}
        {result && !showInput && (
          <div className="mt-6">
            {/* Edit text button */}
            <div className="flex justify-between items-center mb-4">
              <p className="text-sm text-slate-500">
                Click entities to review. <kbd className="px-1.5 py-0.5 bg-slate-100 rounded text-xs">Tab</kbd> to navigate, <kbd className="px-1.5 py-0.5 bg-slate-100 rounded text-xs">↑↓</kbd> to select, <kbd className="px-1.5 py-0.5 bg-slate-100 rounded text-xs">g</kbd> for graph.
              </p>
              <button
                onClick={() => setShowInput(true)}
                className="text-sm text-blue-600 hover:text-blue-700 font-medium"
              >
                Edit text
              </button>
            </div>

            {/* Annotated Text with Inline Popovers */}
            <EntityText
              text={result.text}
              entities={result.entities}
              annotations={annotations}
              activeEntityKey={activeEntityKey}
              onEntityClick={setActiveEntityKey}
              onConceptSelect={handleConceptSelect}
              onViewHierarchy={handleViewHierarchy}
            />

            {/* Entity Review Queue (low confidence first) */}
            <div className="mt-8">
              <h2 className="text-sm font-semibold text-slate-700 mb-3 flex items-center gap-2">
                Review Queue
                <span className="text-slate-400 font-normal">
                  (sorted by confidence, lowest first)
                </span>
              </h2>
              <div className="flex flex-wrap gap-2">
                {sortedEntities.map(entity => {
                  const key = getEntityKey(entity);
                  const isReviewed = annotations[key];
                  const isActive = activeEntityKey === key;
                  const score = entity.candidates[0]?.score ?? 0;

                  return (
                    <button
                      key={key}
                      onClick={() => setActiveEntityKey(key)}
                      className={`group flex items-center gap-2 px-3 py-1.5 rounded-lg text-sm transition-all ${
                        isActive
                          ? 'bg-blue-600 text-white shadow-md'
                          : isReviewed
                          ? 'bg-emerald-50 text-emerald-700 border border-emerald-200'
                          : 'bg-white text-slate-700 border border-slate-200 hover:border-slate-300'
                      }`}
                    >
                      <span className="font-medium">{entity.mention}</span>
                      <span className={`text-xs ${
                        isActive ? 'text-blue-200' :
                        score >= 0.85 ? 'text-emerald-500' :
                        score >= 0.70 ? 'text-amber-500' : 'text-rose-500'
                      }`}>
                        {(score * 100).toFixed(0)}%
                      </span>
                      {isReviewed && !isActive && (
                        <span className="text-emerald-500">✓</span>
                      )}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Stats */}
            <div className="mt-6 flex gap-6 text-sm text-slate-500">
              <span>⏱️ {result.processingTimeMs.toFixed(0)}ms</span>
              <span>📊 {result.entities.length} entities</span>
              <span>✏️ {reviewedCount} reviewed</span>
            </div>
          </div>
        )}

        {/* Empty State */}
        {!result && !showInput && (
          <div className="mt-12 text-center text-slate-500">
            <p>Enter clinical text to extract entities</p>
          </div>
        )}
      </main>

      {/* Concept Graph Panel */}
      <ConceptGraph
        conceptId={graphConceptId}
        onClose={() => setGraphConceptId(null)}
        onNavigate={setGraphConceptId}
      />

      {/* Footer */}
      <footer className={`fixed bottom-0 left-0 bg-white border-t border-slate-200 py-2 text-center text-xs text-slate-400 transition-all ${graphConceptId ? 'right-[700px]' : 'right-0'}`}>
        Prototype with mock data · Production: GLiNER + KRISSBERT
      </footer>
    </div>
  );
}

export default App;
