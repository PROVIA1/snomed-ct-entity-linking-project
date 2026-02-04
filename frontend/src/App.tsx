import { useState, useCallback, useEffect } from 'react';
import { LinkedEntity, EntityLinkingResponse, NOT_LINKED } from './types';
import { linkEntities, checkApiHealth, SHORT_EXAMPLES, FULL_NOTE_EXAMPLES } from './services/api';
import { EntityText } from './components/EntityText';
import { SettingsBar } from './components/SettingsBar';
import { ProgressBar } from './components/ProgressBar';
import { ConceptGraph } from './components/ConceptGraph';
import { SuggestionsPanel } from './components/SuggestionsPanel';
import { ChatPanel } from './components/ChatPanel';
import { AISettingsModal } from './components/AISettingsModal';
import { AIProvider, useAI } from './contexts/AIContext';
import { exportAnnotations, downloadJson } from './utils/export';
import { Loader2, Search, Activity, Download, CheckCheck, AlertCircle, Wifi, WifiOff, Sparkles } from 'lucide-react';

type ApiStatus = 'checking' | 'ready' | 'starting' | 'offline';

function AISettingsButton() {
  const { settings, openModal } = useAI();

  return (
    <button
      onClick={openModal}
      className={`flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium rounded-lg transition-colors ${
        settings.isConfigured
          ? 'text-indigo-600 bg-indigo-50 hover:bg-indigo-100'
          : 'text-slate-500 bg-slate-100 hover:bg-slate-200'
      }`}
      title="Configure AI settings"
    >
      <Sparkles className="w-3.5 h-3.5" />
      {settings.isConfigured ? 'AI Ready' : 'Configure AI'}
    </button>
  );
}

function AppContent() {
  const [inputText, setInputText] = useState('');
  const [result, setResult] = useState<EntityLinkingResponse | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [annotations, setAnnotations] = useState<Record<string, string>>({});
  const [topK, setTopK] = useState(5);
  const [threshold, setThreshold] = useState(0.5);
  const [activeEntityKey, setActiveEntityKey] = useState<string | null>(null);
  const [showInput, setShowInput] = useState(true);
  const [graphConceptId, setGraphConceptId] = useState<string | null>(null);
  const [graphPanelWidth, setGraphPanelWidth] = useState(0);
  const [apiStatus, setApiStatus] = useState<ApiStatus>('checking');

  const getEntityKey = (entity: LinkedEntity) =>
    `${entity.start}_${entity.end}_${entity.mention}`;

  // Check API health on mount and periodically
  useEffect(() => {
    const checkHealth = async () => {
      const health = await checkApiHealth();
      if (!health) {
        setApiStatus('offline');
      } else if (health.status === 'healthy' && health.models_loaded) {
        setApiStatus('ready');
      } else {
        setApiStatus('starting');
      }
    };

    checkHealth();
    const interval = setInterval(checkHealth, 5000);
    return () => clearInterval(interval);
  }, []);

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
    setError(null);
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
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Unknown error';
      setError(message);
      setShowInput(true);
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
    const exportData = exportAnnotations(
      result.text,
      result.entities,
      annotations,
      getEntityKey
    );
    downloadJson(exportData);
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

  const apiStatusBadge = () => {
    switch (apiStatus) {
      case 'checking':
        return (
          <span className="flex items-center gap-1.5 text-xs text-slate-500">
            <Loader2 className="w-3 h-3 animate-spin" />
            Checking API...
          </span>
        );
      case 'ready':
        return (
          <span className="flex items-center gap-1.5 text-xs text-emerald-600">
            <Wifi className="w-3 h-3" />
            API Ready
          </span>
        );
      case 'starting':
        return (
          <span className="flex items-center gap-1.5 text-xs text-amber-600">
            <Loader2 className="w-3 h-3 animate-spin" />
            API Starting...
          </span>
        );
      case 'offline':
        return (
          <span className="flex items-center gap-1.5 text-xs text-rose-600">
            <WifiOff className="w-3 h-3" />
            API Offline
          </span>
        );
    }
  };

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
              <div className="ml-2 pl-3 border-l border-slate-200">
                {apiStatusBadge()}
              </div>
              <div className="ml-2 pl-3 border-l border-slate-200">
                <AISettingsButton />
              </div>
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

      <main
        className="max-w-5xl mx-auto px-6 py-8 transition-all"
        style={{ marginRight: graphPanelWidth > 0 ? graphPanelWidth : undefined }}
      >
        {/* Settings Bar */}
        <SettingsBar
          topK={topK}
          setTopK={setTopK}
          threshold={threshold}
          setThreshold={setThreshold}
          shortExamples={SHORT_EXAMPLES}
          fullNotes={FULL_NOTE_EXAMPLES}
          onExampleSelect={(text) => {
            setInputText(text);
            setResult(null);
            setError(null);
            setShowInput(true);
            setGraphConceptId(null);
          }}
        />

        {/* Error Alert */}
        {error && (
          <div className="mt-6 p-4 bg-rose-50 border border-rose-200 rounded-xl flex items-start gap-3">
            <AlertCircle className="w-5 h-5 text-rose-600 flex-shrink-0 mt-0.5" />
            <div>
              <p className="font-medium text-rose-800">Error</p>
              <p className="text-sm text-rose-700 mt-1">{error}</p>
              {apiStatus === 'offline' && (
                <p className="text-sm text-rose-600 mt-2">
                  Make sure the API is running: <code className="bg-rose-100 px-1 rounded">python run_api.py</code>
                </p>
              )}
            </div>
          </div>
        )}

        {/* Input Area */}
        {showInput && (
          <div className="mt-6 bg-white rounded-xl shadow-sm border border-slate-200 p-6">
            <div className="mb-3">
              <label htmlFor="clinical-text" className="block text-sm font-medium text-slate-700 mb-1">
                Clinical Text
              </label>
              <p className="text-xs text-slate-500">
                Paste or type any clinical note, discharge summary, or medical text below.
                Or select an example from the <strong>Examples</strong> dropdown above.
              </p>
            </div>
            <textarea
              id="clinical-text"
              value={inputText}
              onChange={(e) => setInputText(e.target.value)}
              placeholder="Paste your clinical text here...&#10;&#10;Examples:&#10;• Discharge summaries&#10;• Progress notes&#10;• Radiology reports&#10;• Pathology reports"
              className="w-full h-48 p-4 text-base border border-slate-200 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-transparent resize-y font-mono"
              autoFocus
            />
            <div className="mt-4 flex items-center gap-3">
              <button
                onClick={handleProcess}
                disabled={isLoading || !inputText.trim() || apiStatus === 'offline'}
                className="flex-1 bg-blue-600 hover:bg-blue-700 disabled:bg-slate-300 text-white font-medium py-3 rounded-lg transition-colors flex items-center justify-center gap-2"
              >
                {isLoading ? (
                  <>
                    <Loader2 className="w-5 h-5 animate-spin" />
                    {apiStatus === 'starting' ? 'Waiting for API...' : 'Processing...'}
                  </>
                ) : (
                  <>
                    <Search className="w-5 h-5" />
                    Extract Entities
                  </>
                )}
              </button>
              {inputText.trim() && (
                <button
                  onClick={() => setInputText('')}
                  className="px-4 py-3 text-slate-600 hover:text-slate-800 hover:bg-slate-100 rounded-lg transition-colors text-sm font-medium"
                >
                  Clear
                </button>
              )}
            </div>
            {apiStatus === 'starting' && (
              <p className="mt-3 text-sm text-amber-600 text-center">
                API is loading models. First request may take 30-60 seconds.
              </p>
            )}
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
              noteText={result.text}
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
                  const annotation = annotations[key];
                  const isReviewed = !!annotation;
                  const isNotLinked = annotation === NOT_LINKED;
                  const isActive = activeEntityKey === key;
                  const score = entity.candidates[0]?.score ?? 0;

                  return (
                    <button
                      key={key}
                      onClick={() => setActiveEntityKey(key)}
                      className={`group flex items-center gap-2 px-3 py-1.5 rounded-lg text-sm transition-all ${
                        isActive
                          ? 'bg-blue-600 text-white shadow-md'
                          : isNotLinked
                          ? 'bg-rose-50 text-rose-700 border border-rose-200'
                          : isReviewed
                          ? 'bg-emerald-50 text-emerald-700 border border-emerald-200'
                          : 'bg-white text-slate-700 border border-slate-200 hover:border-slate-300'
                      }`}
                    >
                      <span className={`font-medium ${isNotLinked && !isActive ? 'line-through' : ''}`}>
                        {entity.mention}
                      </span>
                      {!isNotLinked && (
                        <span className={`text-xs ${
                          isActive ? 'text-blue-200' :
                          score >= 0.85 ? 'text-emerald-500' :
                          score >= 0.70 ? 'text-amber-500' : 'text-rose-500'
                        }`}>
                          {(score * 100).toFixed(0)}%
                        </span>
                      )}
                      {isNotLinked && !isActive && (
                        <span className="text-rose-500">✗</span>
                      )}
                      {isReviewed && !isNotLinked && !isActive && (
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

            {/* Suggestions and Chat Panels */}
            <div className="mt-8 grid grid-cols-1 lg:grid-cols-2 gap-6">
              <SuggestionsPanel
                entities={result.entities}
                annotations={annotations}
                onEntityClick={setActiveEntityKey}
                getEntityKey={getEntityKey}
              />
              <ChatPanel
                noteText={result.text}
                entities={result.entities}
                annotations={annotations}
                onEntityClick={setActiveEntityKey}
                getEntityKey={getEntityKey}
              />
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
        onWidthChange={setGraphPanelWidth}
      />

      {/* Footer */}
      <footer
        className="fixed bottom-0 left-0 bg-white border-t border-slate-200 py-2 text-center text-xs text-slate-400 transition-all"
        style={{ right: graphPanelWidth > 0 ? graphPanelWidth : 0 }}
      >
        GLiNER + KRISSBERT Pipeline · API at localhost:8000
      </footer>

      {/* AI Settings Modal */}
      <AISettingsModal />
    </div>
  );
}

function App() {
  return (
    <AIProvider>
      <AppContent />
    </AIProvider>
  );
}

export default App;
