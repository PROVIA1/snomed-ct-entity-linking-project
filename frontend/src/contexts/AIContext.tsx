import { createContext, useContext, useState, useEffect, ReactNode, useCallback, useRef } from 'react';
import { AnalysisResult, LinkedEntity } from '../types';
import { analyzeEntity } from '../services/azureOpenAI';

export interface AISettings {
  endpoint: string;
  apiKey: string;
  deploymentName: string;
  apiVersion: string;
  isConfigured: boolean;
}

interface BatchAnalysisState {
  isRunning: boolean;
  completed: number;
  total: number;
}

interface AIContextType {
  settings: AISettings;
  updateSettings: (settings: Partial<AISettings>) => void;
  isModalOpen: boolean;
  openModal: () => void;
  closeModal: () => void;
  // Analysis cache by entityKey
  analysisCache: Record<string, AnalysisResult>;
  cacheAnalysis: (entityKey: string, result: AnalysisResult) => void;
  getAnalysis: (entityKey: string) => AnalysisResult | null;
  clearAnalysisCache: () => void;
  // Batch analysis
  batchAnalysis: BatchAnalysisState;
  analyzeAllEntities: (
    entities: LinkedEntity[],
    noteText: string,
    getEntityKey: (entity: LinkedEntity) => string
  ) => Promise<void>;
  cancelBatchAnalysis: () => void;
}

const AIContext = createContext<AIContextType | null>(null);

export function AIProvider({ children }: { children: ReactNode }) {
  const [settings, setSettings] = useState<AISettings>(() => {
    // Try to load from localStorage first
    const saved = localStorage.getItem('ai-settings');
    if (saved) {
      try {
        const parsed = JSON.parse(saved);
        return { ...parsed, isConfigured: !!(parsed.endpoint && parsed.apiKey && parsed.deploymentName) };
      } catch {
        // Fall through to env vars
      }
    }

    // Load from environment variables (Vite exposes VITE_ prefixed vars)
    const endpoint = import.meta.env.VITE_AZURE_OPENAI_ENDPOINT || '';
    const apiKey = import.meta.env.VITE_AZURE_OPENAI_API_KEY || '';
    const deploymentName = import.meta.env.VITE_AZURE_OPENAI_DEPLOYMENT_NAME || '';
    const apiVersion = import.meta.env.VITE_AZURE_OPENAI_API_VERSION || '2024-02-15-preview';

    return {
      endpoint,
      apiKey,
      deploymentName,
      apiVersion,
      isConfigured: !!(endpoint && apiKey && deploymentName),
    };
  });

  const [isModalOpen, setIsModalOpen] = useState(false);
  const [analysisCache, setAnalysisCache] = useState<Record<string, AnalysisResult>>({});
  const [batchAnalysis, setBatchAnalysis] = useState<BatchAnalysisState>({
    isRunning: false,
    completed: 0,
    total: 0,
  });
  const cancelBatchRef = useRef(false);

  // Save to localStorage when settings change
  useEffect(() => {
    localStorage.setItem('ai-settings', JSON.stringify(settings));
  }, [settings]);

  const updateSettings = (newSettings: Partial<AISettings>) => {
    setSettings(prev => {
      const updated = { ...prev, ...newSettings };
      updated.isConfigured = !!(updated.endpoint && updated.apiKey && updated.deploymentName);
      return updated;
    });
  };

  const cacheAnalysis = (entityKey: string, result: AnalysisResult) => {
    setAnalysisCache(prev => ({ ...prev, [entityKey]: result }));
  };

  const getAnalysis = (entityKey: string): AnalysisResult | null => {
    return analysisCache[entityKey] || null;
  };

  const clearAnalysisCache = () => {
    setAnalysisCache({});
  };

  const cancelBatchAnalysis = useCallback(() => {
    cancelBatchRef.current = true;
  }, []);

  const analyzeAllEntities = useCallback(async (
    entities: LinkedEntity[],
    noteText: string,
    getEntityKey: (entity: LinkedEntity) => string
  ) => {
    // Filter out already analyzed entities
    const toAnalyze = entities.filter(e => !analysisCache[getEntityKey(e)]);

    if (toAnalyze.length === 0) return;

    cancelBatchRef.current = false;
    setBatchAnalysis({
      isRunning: true,
      completed: 0,
      total: toAnalyze.length,
    });

    for (let i = 0; i < toAnalyze.length; i++) {
      // Check for cancellation (using ref for immediate response)
      if (cancelBatchRef.current) {
        break;
      }

      const entity = toAnalyze[i];
      const entityKey = getEntityKey(entity);

      try {
        const result = await analyzeEntity({
          entity,
          noteText,
          settings,
        });

        setAnalysisCache(prev => ({ ...prev, [entityKey]: result }));
      } catch (err) {
        // Store error in cache
        setAnalysisCache(prev => ({
          ...prev,
          [entityKey]: {
            verdict: 'uncertain',
            recommendedConceptId: null,
            reasoning: '',
            keyFactors: [],
            error: err instanceof Error ? err.message : 'Analysis failed',
          },
        }));
      }

      setBatchAnalysis(prev => ({
        ...prev,
        completed: i + 1,
      }));
    }

    setBatchAnalysis(prev => ({
      ...prev,
      isRunning: false,
    }));
  }, [settings, analysisCache]);

  return (
    <AIContext.Provider
      value={{
        settings,
        updateSettings,
        isModalOpen,
        openModal: () => setIsModalOpen(true),
        closeModal: () => setIsModalOpen(false),
        analysisCache,
        cacheAnalysis,
        getAnalysis,
        clearAnalysisCache,
        batchAnalysis,
        analyzeAllEntities,
        cancelBatchAnalysis,
      }}
    >
      {children}
    </AIContext.Provider>
  );
}

export function useAI() {
  const context = useContext(AIContext);
  if (!context) {
    throw new Error('useAI must be used within an AIProvider');
  }
  return context;
}
