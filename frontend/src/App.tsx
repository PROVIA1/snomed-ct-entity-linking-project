import { useState, useCallback, useEffect } from 'react';
import { LinkedEntity, EntityLinkingResponse, ColorMode } from './types';
import { linkEntities, checkApiHealth, SHORT_EXAMPLES, FULL_NOTE_EXAMPLES } from './services/api';
import { EntityText } from './components/EntityText';
import { SettingsBar } from './components/SettingsBar';
import { ProgressBar } from './components/ProgressBar';
import { MentionPanel } from './components/MentionPanel';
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
  const { clearAnalysisCache, settings, analyzeAllEntities, batchAnalysis, cancelBatchAnalysis, analysisCache } = useAI();
  const [inputText, setInputText] = useState('');
  const [result, setResult] = useState<EntityLinkingResponse | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [annotations, setAnnotations] = useState<Record<string, string>>({});
  const [topK, setTopK] = useState(5);
  const [threshold, setThreshold] = useState(0.5);
  const [activeEntityKey, setActiveEntityKey] = useState<string | null>(null);
  const [showInput, setShowInput] = useState(true);
  const [apiStatus, setApiStatus] = useState<ApiStatus>('checking');
  const [mentionPanelWidth, setMentionPanelWidth] = useState(0);
  const [colorMode, setColorMode] = useState<ColorMode>('ambiguity');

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
    clearAnalysisCache(); // Clear AI analysis cache when processing new text
    setShowInput(false);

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
  }, [inputText, topK, threshold, clearAnalysisCache]);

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

  // Get active entity and navigation helpers
  const activeEntity = activeEntityKey
    ? result?.entities.find(e => getEntityKey(e) === activeEntityKey) || null
    : null;

  const activeEntityIndex = activeEntityKey
    ? sortedEntities.findIndex(e => getEntityKey(e) === activeEntityKey)
    : -1;

  const handleNextEntity = useCallback(() => {
    if (activeEntityIndex < sortedEntities.length - 1) {
      setActiveEntityKey(getEntityKey(sortedEntities[activeEntityIndex + 1]));
    }
  }, [activeEntityIndex, sortedEntities]);

  const handlePreviousEntity = useCallback(() => {
    if (activeEntityIndex > 0) {
      setActiveEntityKey(getEntityKey(sortedEntities[activeEntityIndex - 1]));
    }
  }, [activeEntityIndex, sortedEntities]);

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

            {/* Score Mode Toggle - Prominent segmented control */}
            <div className="flex items-center gap-2">
              <span className="text-xs text-slate-500 hidden sm:inline">Highlight by:</span>
              <div className="flex rounded-lg p-0.5 bg-slate-200">
                <button
                  onClick={() => setColorMode('ambiguity')}
                  className={`flex items-center gap-1.5 px-3 py-1.5 text-sm font-medium rounded-md transition-all ${
                    colorMode === 'ambiguity'
                      ? 'bg-amber-500 text-white shadow-sm'
                      : 'text-slate-600 hover:text-slate-800 hover:bg-slate-300'
                  }`}
                  title="Ambiguity: Colors show how close alternatives are (high = many similar candidates)"
                >
                  <AlertCircle className="w-4 h-4" />
                  <span>Ambiguity</span>
                </button>
                <button
                  onClick={() => setColorMode('confidence')}
                  className={`flex items-center gap-1.5 px-3 py-1.5 text-sm font-medium rounded-md transition-all ${
                    colorMode === 'confidence'
                      ? 'bg-blue-500 text-white shadow-sm'
                      : 'text-slate-600 hover:text-slate-800 hover:bg-slate-300'
                  }`}
                  title="Confidence: Colors show raw model confidence score"
                >
                  <Activity className="w-4 h-4" />
                  <span>Confidence</span>
                </button>
              </div>
            </div>

            {result && (
              <div className="flex items-center gap-3">
                <ProgressBar reviewed={reviewedCount} total={totalCount} />

                {/* AI Analyze All Button */}
                {settings.isConfigured && (
                  batchAnalysis.isRunning ? (
                    <div className="flex items-center gap-2 px-3 py-1.5 text-sm font-medium text-indigo-700 bg-indigo-50 rounded-lg">
                      <Loader2 className="w-4 h-4 animate-spin" />
                      <span>{batchAnalysis.completed}/{batchAnalysis.total}</span>
                      <button
                        onClick={cancelBatchAnalysis}
                        className="ml-1 text-indigo-500 hover:text-indigo-700"
                        title="Cancel"
                      >
                        ×
                      </button>
                    </div>
                  ) : (
                    <button
                      onClick={() => analyzeAllEntities(result.entities, result.text, getEntityKey)}
                      disabled={Object.keys(analysisCache).length === result.entities.length}
                      className="flex items-center gap-1.5 px-3 py-1.5 text-sm font-medium text-indigo-700 bg-indigo-50 hover:bg-indigo-100 disabled:opacity-50 disabled:cursor-not-allowed rounded-lg transition-colors"
                      title="Run AI analysis on all mentions"
                    >
                      <Sparkles className="w-4 h-4" />
                      AI Analyze All
                    </button>
                  )
                )}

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
        style={{ marginRight: mentionPanelWidth > 0 ? mentionPanelWidth : undefined }}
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

        {/* Loading State */}
        {isLoading && !showInput && (
          <div className="mt-6 flex flex-col items-center justify-center py-16">
            <Loader2 className="w-12 h-12 text-blue-500 animate-spin mb-4" />
            <h3 className="text-lg font-medium text-slate-700 mb-2">
              Extracting entities...
            </h3>
            <p className="text-sm text-slate-500 text-center max-w-md">
              Identifying medical terms and linking them to SNOMED CT concepts.
              {apiStatus === 'starting' && (
                <span className="block mt-2 text-amber-600">
                  API is warming up. First request may take 30-60 seconds.
                </span>
              )}
            </p>
          </div>
        )}

        {/* Results */}
        {result && !showInput && !isLoading && (
          <div className="mt-6">
            {/* Edit text button */}
            <div className="flex justify-between items-center mb-4">
              <p className="text-sm text-slate-500">
                Click highlighted entities to review and confirm their SNOMED CT mappings.
              </p>
              <button
                onClick={() => setShowInput(true)}
                className="text-sm text-blue-600 hover:text-blue-700 font-medium"
              >
                Edit text
              </button>
            </div>

            {/* Annotated Text */}
            <EntityText
              text={result.text}
              entities={result.entities}
              annotations={annotations}
              activeEntityKey={activeEntityKey}
              onEntityClick={setActiveEntityKey}
              colorMode={colorMode}
            />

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

      {/* Mention Review Panel */}
      <MentionPanel
        entity={activeEntity}
        entityKey={activeEntityKey}
        noteText={result?.text || ''}
        annotation={activeEntityKey ? annotations[activeEntityKey] : undefined}
        onSelect={(conceptId) => activeEntityKey && handleConceptSelect(activeEntityKey, conceptId)}
        onClose={() => setActiveEntityKey(null)}
        onNext={handleNextEntity}
        onPrevious={handlePreviousEntity}
        hasNext={activeEntityIndex < sortedEntities.length - 1}
        hasPrevious={activeEntityIndex > 0}
        currentIndex={activeEntityIndex}
        totalCount={sortedEntities.length}
        onWidthChange={setMentionPanelWidth}
      />

      {/* Footer */}
      <footer
        className="fixed bottom-0 left-0 bg-white border-t border-slate-200 py-2 text-center text-xs text-slate-400 transition-all"
        style={{ right: mentionPanelWidth > 0 ? mentionPanelWidth : 0 }}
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
