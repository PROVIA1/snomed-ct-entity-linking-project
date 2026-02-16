import { createContext, useContext, useState, useEffect, ReactNode } from 'react';

export interface AISettings {
  endpoint: string;
  apiKey: string;
  deploymentName: string;
  apiVersion: string;
  isConfigured: boolean;
}

interface AIContextType {
  settings: AISettings;
  updateSettings: (settings: Partial<AISettings>) => void;
  isModalOpen: boolean;
  openModal: () => void;
  closeModal: () => void;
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

  return (
    <AIContext.Provider
      value={{
        settings,
        updateSettings,
        isModalOpen,
        openModal: () => setIsModalOpen(true),
        closeModal: () => setIsModalOpen(false),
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
