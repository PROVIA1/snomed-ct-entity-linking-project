import { useState, useCallback, useEffect, useMemo, useRef } from 'react';
import { LinkedEntity, EntityLinkingResponse, ColorMode, HierarchyResponse } from './types';
import { AppConfig, loadConfig, needsLLM } from './config';
import { EntityResolver } from './resolvers/types';
import { SnowstormResolver } from './resolvers/snowstormResolver';
import { CustomBackendResolver } from './resolvers/customBackendResolver';
import { LLMOnlyResolver } from './resolvers/llmOnlyResolver';
import { EntityText } from './components/EntityText';
import { SettingsBar } from './components/SettingsBar';
import { ProgressBar } from './components/ProgressBar';
import { MentionPanel } from './components/MentionPanel';
import { SuggestionsPanel } from './components/SuggestionsPanel';
import { ChatPanel } from './components/ChatPanel';
import { ProviderSettings } from './components/ProviderSettings';
import { SetupWizard } from './components/SetupWizard';
import { LLMProvider_, useLLM } from './contexts/LLMContext';
import { SHORT_EXAMPLES, FULL_NOTE_EXAMPLES } from './services/examples';
import { exportAnnotations, downloadJson } from './utils/export';
import { OpenAIProvider } from './services/llm/openai';
import { AzureOpenAIProvider } from './services/llm/azure';
import { SnowstormClient } from './services/snowstorm';
import { Loader2, Search, Activity, Download, CheckCheck, AlertCircle, Sparkles, Settings } from 'lucide-react';

type ResolverStatus = 'checking' | 'ready' | 'error';

function LLMSettingsButton() {
  const { settings, openModal } = useLLM();
  return (
    <button
      onClick={openModal}
      className={`flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium rounded-lg transition-colors ${
        settings.isConfigured
          ? 'text-indigo-600 bg-indigo-50 hover:bg-indigo-100'
          : 'text-slate-500 bg-slate-100 hover:bg-slate-200'
      }`}
      title="Configure LLM settings"
    >
      <Sparkles className="w-3.5 h-3.5" />
      {settings.isConfigured ? 'AI Ready' : 'Configure AI'}
    </button>
  );
}

function createResolver(config: AppConfig): EntityResolver | null {
  try {
    if (config.resolverMode === 'snowstorm') {
      const llmProvider = config.llmProvider === 'openai'
        ? new OpenAIProvider(config.openai.apiKey, config.openai.model)
        : new AzureOpenAIProvider(config.azure.endpoint, config.azure.apiKey, config.azure.deploymentName, config.azure.apiVersion);
      return new SnowstormResolver(llmProvider, new SnowstormClient(config.snowstormUrl));
    }
    if (config.resolverMode === 'custom-backend') {
      return new CustomBackendResolver(config.customBackendUrl);
    }
    if (config.resolverMode === 'llm-only') {
      const llmProvider = config.llmProvider === 'openai'
        ? new OpenAIProvider(config.openai.apiKey, config.openai.model)
        : new AzureOpenAIProvider(config.azure.endpoint, config.azure.apiKey, config.azure.deploymentName, config.azure.apiVersion);
      return new LLMOnlyResolver(llmProvider);
    }
  } catch {
    return null;
  }
  return null;
}

function AppContent() {
  const { clearAnalysisCache, settings, analyzeAllEntities, batchAnalysis, cancelBatchAnalysis, analysisCache } = useLLM();
  const [config, setConfig] = useState<AppConfig>(() => loadConfig());
  const [showWizard, setShowWizard] = useState(!config.setupComplete);

  const resolver = useMemo(() => createResolver(config), [config]);
  const resolverRef = useRef(resolver);
  resolverRef.current = resolver;

  const [resolverStatus, setResolverStatus] = useState<ResolverStatus>('checking');
  const [inputText, setInputText] = useState('');
  const [result, setResult] = useState<EntityLinkingResponse | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [annotations, setAnnotations] = useState<Record<string, string>>({});
  const [topK, setTopK] = useState(5);
  const [threshold, setThreshold] = useState(0.5);
  const [activeEntityKey, setActiveEntityKey] = useState<string | null>(null);
  const [showInput, setShowInput] = useState(true);
  const [mentionPanelWidth, setMentionPanelWidth] = useState(0);
  const [colorMode, setColorMode] = useState<ColorMode>('ambiguity');

  const getEntityKey = (entity: LinkedEntity) =>
    `${entity.start}_${entity.end}_${entity.mention}`;

  useEffect(() => {
    if (!resolver) {
      setResolverStatus('error');
      return;
    }
    let cancelled = false;
    const check = async () => {
      setResolverStatus('checking');
      try {
        const health = await resolver.checkHealth();
        if (!cancelled) setResolverStatus(health.ok ? 'ready' : 'error');
      } catch {
        if (!cancelled) setResolverStatus('error');
      }
    };
    check();
    return () => { cancelled = true; };
  }, [resolver]);

  const sortedEntities = result?.entities
    ? [...result.entities].sort((a, b) => (a.candidates[0]?.score ?? 0) - (b.candidates[0]?.score ?? 0))
    : [];

  const findNextUnreviewed = useCallback((currentKey: string | null) => {
    if (!result) return null;
    const currentIdx = sortedEntities.findIndex(e => getEntityKey(e) === currentKey);
    for (let i = currentIdx + 1; i < sortedEntities.length; i++) {
      const key = getEntityKey(sortedEntities[i]);
      if (!annotations[key]) return key;
    }
    for (let i = 0; i < currentIdx; i++) {
      const key = getEntityKey(sortedEntities[i]);
      if (!annotations[key]) return key;
    }
    return null;
  }, [result, sortedEntities, annotations]);

  const handleProcess = useCallback(async () => {
    if (!resolver) return;
    setIsLoading(true);
    setError(null);
    setActiveEntityKey(null);
    setAnnotations({});
    clearAnalysisCache();
    setShowInput(false);

    try {
      const response = await resolver.extractAndLink(inputText, { topK, threshold });
      setResult(response);
      if (response.entities.length > 0) {
        const sorted = [...response.entities].sort((a, b) =>
          (a.candidates[0]?.score ?? 0) - (b.candidates[0]?.score ?? 0)
        );
        setActiveEntityKey(getEntityKey(sorted[0]));
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unknown error');
      setShowInput(true);
    } finally {
      setIsLoading(false);
    }
  }, [inputText, topK, threshold, clearAnalysisCache, resolver]);

  const handleConceptSelect = useCallback((entityKey: string, conceptId: string) => {
    setAnnotations(prev => ({ ...prev, [entityKey]: conceptId }));
    const next = findNextUnreviewed(entityKey);
    if (next) setTimeout(() => setActiveEntityKey(next), 150);
    else setActiveEntityKey(null);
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
    const exportData = exportAnnotations(result.text, result.entities, annotations, getEntityKey);
    downloadJson(exportData);
  }, [result, annotations]);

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

  const fetchHierarchy = useCallback(async (conceptId: string): Promise<HierarchyResponse | null> => {
    if (!resolverRef.current) return null;
    return resolverRef.current.getHierarchy(conceptId);
  }, []);

  const handleSetupComplete = (newConfig: AppConfig) => {
    setConfig(newConfig);
    setShowWizard(false);
  };

  const handleReconfigure = () => {
    setShowWizard(true);
  };

  const reviewedCount = Object.keys(annotations).length;
  const totalCount = result?.entities.length ?? 0;
  const supportsHierarchy = resolver?.capabilities.supportsHierarchy ?? false;

  if (showWizard) {
    return <SetupWizard onComplete={handleSetupComplete} />;
  }

  const modeLabel = config.resolverMode === 'snowstorm'
    ? 'Snowstorm'
    : config.resolverMode === 'custom-backend'
    ? 'Custom Backend'
    : 'LLM Only';

  return (
    <div className="min-h-screen bg-slate-50">
      <header className="bg-white border-b border-slate-200 sticky top-0 z-40">
        <div className="max-w-5xl mx-auto px-6 py-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-3">
              <Activity className="w-6 h-6 text-blue-600" />
              <h1 className="text-lg font-semibold text-slate-800">SNOMED CT Annotator</h1>
              <div className="ml-2 pl-3 border-l border-slate-200">
                <span className={`flex items-center gap-1.5 text-xs ${
                  resolverStatus === 'ready' ? 'text-emerald-600' : resolverStatus === 'checking' ? 'text-slate-500' : 'text-rose-600'
                }`}>
                  {resolverStatus === 'checking' && <Loader2 className="w-3 h-3 animate-spin" />}
                  {resolverStatus === 'ready' && <span className="w-2 h-2 bg-emerald-500 rounded-full" />}
                  {resolverStatus === 'error' && <AlertCircle className="w-3 h-3" />}
                  {modeLabel}
                </span>
              </div>
              {needsLLM(config.resolverMode) && (
                <div className="ml-2 pl-3 border-l border-slate-200">
                  <LLMSettingsButton />
                </div>
              )}
              <div className="ml-2 pl-3 border-l border-slate-200">
                <button
                  onClick={handleReconfigure}
                  className="flex items-center gap-1 px-2 py-1 text-xs text-slate-500 hover:text-slate-700 hover:bg-slate-100 rounded transition-colors"
                  title="Reconfigure setup"
                >
                  <Settings className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>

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
                  title="Ambiguity: Colors show how close alternatives are"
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

                {settings.isConfigured && (
                  batchAnalysis.isRunning ? (
                    <div className="flex items-center gap-2 px-3 py-1.5 text-sm font-medium text-indigo-700 bg-indigo-50 rounded-lg">
                      <Loader2 className="w-4 h-4 animate-spin" />
                      <span>{batchAnalysis.completed}/{batchAnalysis.total}</span>
                      <button onClick={cancelBatchAnalysis} className="ml-1 text-indigo-500 hover:text-indigo-700" title="Cancel">&times;</button>
                    </div>
                  ) : (
                    <button
                      onClick={() => analyzeAllEntities(result.entities, result.text, getEntityKey)}
                      disabled={Object.keys(analysisCache).length === result.entities.length}
                      className="flex items-center gap-1.5 px-3 py-1.5 text-sm font-medium text-indigo-700 bg-indigo-50 hover:bg-indigo-100 disabled:opacity-50 disabled:cursor-not-allowed rounded-lg transition-colors"
                      title="Run AI analysis on all mentions"
                    >
                      <Sparkles className="w-4 h-4" />AI Analyze All
                    </button>
                  )
                )}

                <button
                  onClick={handleAcceptAll}
                  disabled={reviewedCount === totalCount}
                  className="flex items-center gap-1.5 px-3 py-1.5 text-sm font-medium text-emerald-700 bg-emerald-50 hover:bg-emerald-100 disabled:opacity-50 disabled:cursor-not-allowed rounded-lg transition-colors"
                >
                  <CheckCheck className="w-4 h-4" />Accept All
                </button>

                <button
                  onClick={handleExport}
                  className="flex items-center gap-1.5 px-3 py-1.5 text-sm font-medium text-blue-700 bg-blue-50 hover:bg-blue-100 rounded-lg transition-colors"
                >
                  <Download className="w-4 h-4" />Export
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

        {error && (
          <div className="mt-6 p-4 bg-rose-50 border border-rose-200 rounded-xl flex items-start gap-3">
            <AlertCircle className="w-5 h-5 text-rose-600 flex-shrink-0 mt-0.5" />
            <div>
              <p className="font-medium text-rose-800">Error</p>
              <p className="text-sm text-rose-700 mt-1">{error}</p>
            </div>
          </div>
        )}

        {showInput && (
          <div className="mt-6 bg-white rounded-xl shadow-sm border border-slate-200 p-6">
            <div className="mb-3">
              <label htmlFor="clinical-text" className="block text-sm font-medium text-slate-700 mb-1">Clinical Text</label>
              <p className="text-xs text-slate-500">
                Paste or type any clinical note, discharge summary, or medical text below.
                Or select an example from the <strong>Examples</strong> dropdown above.
              </p>
            </div>
            <textarea
              id="clinical-text"
              value={inputText}
              onChange={(e) => setInputText(e.target.value)}
              placeholder={"Paste your clinical text here...\n\nExamples:\n• Discharge summaries\n• Progress notes\n• Radiology reports\n• Pathology reports"}
              className="w-full h-48 p-4 text-base border border-slate-200 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-transparent resize-y font-mono"
              autoFocus
            />
            <div className="mt-4 flex items-center gap-3">
              <button
                onClick={handleProcess}
                disabled={isLoading || !inputText.trim() || resolverStatus === 'error'}
                className="flex-1 bg-blue-600 hover:bg-blue-700 disabled:bg-slate-300 text-white font-medium py-3 rounded-lg transition-colors flex items-center justify-center gap-2"
              >
                {isLoading ? (
                  <><Loader2 className="w-5 h-5 animate-spin" />Processing...</>
                ) : (
                  <><Search className="w-5 h-5" />Extract Entities</>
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
          </div>
        )}

        {isLoading && !showInput && (
          <div className="mt-6 flex flex-col items-center justify-center py-16">
            <Loader2 className="w-12 h-12 text-blue-500 animate-spin mb-4" />
            <h3 className="text-lg font-medium text-slate-700 mb-2">Extracting entities...</h3>
            <p className="text-sm text-slate-500 text-center max-w-md">
              Identifying medical terms and linking them to SNOMED CT concepts.
            </p>
          </div>
        )}

        {result && !showInput && !isLoading && (
          <div className="mt-6">
            <div className="flex justify-between items-center mb-4">
              <p className="text-sm text-slate-500">
                Click highlighted entities to review and confirm their SNOMED CT mappings.
              </p>
              <button onClick={() => setShowInput(true)} className="text-sm text-blue-600 hover:text-blue-700 font-medium">
                Edit text
              </button>
            </div>

            <EntityText
              text={result.text}
              entities={result.entities}
              annotations={annotations}
              activeEntityKey={activeEntityKey}
              onEntityClick={setActiveEntityKey}
              colorMode={colorMode}
            />

            <div className="mt-6 flex gap-6 text-sm text-slate-500">
              <span>{result.processingTimeMs.toFixed(0)}ms</span>
              <span>{result.entities.length} entities</span>
              <span>{reviewedCount} reviewed</span>
            </div>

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
              />
            </div>
          </div>
        )}

        {!result && !showInput && (
          <div className="mt-12 text-center text-slate-500">
            <p>Enter clinical text to extract entities</p>
          </div>
        )}
      </main>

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
        supportsHierarchy={supportsHierarchy}
        fetchHierarchy={fetchHierarchy}
      />

      <footer
        className="fixed bottom-0 left-0 bg-white border-t border-slate-200 py-2 text-center text-xs text-slate-400 transition-all"
        style={{ right: mentionPanelWidth > 0 ? mentionPanelWidth : 0 }}
      >
        SNOMED CT Annotator &middot; {modeLabel} mode
      </footer>

      <ProviderSettings />
    </div>
  );
}

export default function App() {
  return (
    <LLMProvider_>
      <AppContent />
    </LLMProvider_>
  );
}
