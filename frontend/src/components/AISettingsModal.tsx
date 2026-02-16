import { useState, useEffect } from 'react';
import { X, Sparkles, Eye, EyeOff, AlertTriangle, Check } from 'lucide-react';
import { useAI } from '../contexts/AIContext';

export function AISettingsModal() {
  const { settings, updateSettings, isModalOpen, closeModal } = useAI();
  const [localSettings, setLocalSettings] = useState(settings);
  const [showApiKey, setShowApiKey] = useState(false);
  const [testStatus, setTestStatus] = useState<'idle' | 'testing' | 'success' | 'error'>('idle');
  const [testError, setTestError] = useState<string | null>(null);

  useEffect(() => {
    if (isModalOpen) {
      setLocalSettings(settings);
      setTestStatus('idle');
      setTestError(null);
    }
  }, [isModalOpen, settings]);

  if (!isModalOpen) return null;

  const handleSave = () => {
    updateSettings(localSettings);
    closeModal();
  };

  const handleTest = async () => {
    setTestStatus('testing');
    setTestError(null);

    try {
      const url = `${localSettings.endpoint}/openai/deployments/${localSettings.deploymentName}/chat/completions?api-version=${localSettings.apiVersion}`;

      const response = await fetch(url, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'api-key': localSettings.apiKey,
        },
        body: JSON.stringify({
          messages: [{ role: 'user', content: 'Say "OK" if you can read this.' }],
          max_tokens: 10,
        }),
      });

      if (!response.ok) {
        const errorText = await response.text();
        throw new Error(`API returned ${response.status}: ${errorText}`);
      }

      setTestStatus('success');
    } catch (err) {
      setTestStatus('error');
      setTestError(err instanceof Error ? err.message : 'Connection failed');
    }
  };

  const handleClear = () => {
    setLocalSettings({
      endpoint: '',
      apiKey: '',
      deploymentName: '',
      apiVersion: '2024-02-15-preview',
      isConfigured: false,
    });
    setTestStatus('idle');
  };

  const isValid = localSettings.endpoint && localSettings.apiKey && localSettings.deploymentName;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/50">
      <div className="bg-white rounded-xl shadow-2xl w-full max-w-lg mx-4 overflow-hidden">
        {/* Header */}
        <div className="flex items-center justify-between px-6 py-4 border-b border-slate-200 bg-gradient-to-r from-indigo-50 to-purple-50">
          <div className="flex items-center gap-3">
            <div className="p-2 bg-indigo-100 rounded-lg">
              <Sparkles className="w-5 h-5 text-indigo-600" />
            </div>
            <div>
              <h2 className="font-semibold text-slate-800">AI Settings</h2>
              <p className="text-xs text-slate-500">Configure Azure OpenAI for entity analysis</p>
            </div>
          </div>
          <button
            onClick={closeModal}
            className="p-2 text-slate-400 hover:text-slate-600 hover:bg-slate-100 rounded-lg transition-colors"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Content */}
        <div className="p-6 space-y-4">
          {/* Security Warning */}
          <div className="flex items-start gap-3 p-3 bg-amber-50 border border-amber-200 rounded-lg">
            <AlertTriangle className="w-5 h-5 text-amber-500 flex-shrink-0 mt-0.5" />
            <div className="text-sm text-amber-800">
              <p className="font-medium">Development Use Only</p>
              <p className="text-xs mt-1 text-amber-700">
                API keys are stored in your browser. Do not use in production.
              </p>
            </div>
          </div>

          {/* Endpoint */}
          <div>
            <label className="block text-sm font-medium text-slate-700 mb-1">
              Azure OpenAI Endpoint
            </label>
            <input
              type="url"
              value={localSettings.endpoint}
              onChange={(e) => setLocalSettings(s => ({ ...s, endpoint: e.target.value }))}
              placeholder="https://your-resource.openai.azure.com"
              className="w-full px-3 py-2 border border-slate-300 rounded-lg focus:ring-2 focus:ring-indigo-500 focus:border-transparent text-sm"
            />
          </div>

          {/* API Key */}
          <div>
            <label className="block text-sm font-medium text-slate-700 mb-1">
              API Key
            </label>
            <div className="relative">
              <input
                type={showApiKey ? 'text' : 'password'}
                value={localSettings.apiKey}
                onChange={(e) => setLocalSettings(s => ({ ...s, apiKey: e.target.value }))}
                placeholder="Your Azure OpenAI API key"
                className="w-full px-3 py-2 pr-10 border border-slate-300 rounded-lg focus:ring-2 focus:ring-indigo-500 focus:border-transparent text-sm font-mono"
              />
              <button
                type="button"
                onClick={() => setShowApiKey(!showApiKey)}
                className="absolute right-2 top-1/2 -translate-y-1/2 p-1 text-slate-400 hover:text-slate-600"
              >
                {showApiKey ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
              </button>
            </div>
          </div>

          {/* Deployment Name */}
          <div>
            <label className="block text-sm font-medium text-slate-700 mb-1">
              Deployment Name
            </label>
            <input
              type="text"
              value={localSettings.deploymentName}
              onChange={(e) => setLocalSettings(s => ({ ...s, deploymentName: e.target.value }))}
              placeholder="gpt-4o or your deployment name"
              className="w-full px-3 py-2 border border-slate-300 rounded-lg focus:ring-2 focus:ring-indigo-500 focus:border-transparent text-sm"
            />
          </div>

          {/* API Version */}
          <div>
            <label className="block text-sm font-medium text-slate-700 mb-1">
              API Version
            </label>
            <input
              type="text"
              value={localSettings.apiVersion}
              onChange={(e) => setLocalSettings(s => ({ ...s, apiVersion: e.target.value }))}
              placeholder="2024-02-15-preview"
              className="w-full px-3 py-2 border border-slate-300 rounded-lg focus:ring-2 focus:ring-indigo-500 focus:border-transparent text-sm font-mono"
            />
          </div>

          {/* Test Connection */}
          {testStatus === 'error' && testError && (
            <div className="p-3 bg-rose-50 border border-rose-200 rounded-lg text-sm text-rose-700">
              {testError}
            </div>
          )}
          {testStatus === 'success' && (
            <div className="p-3 bg-emerald-50 border border-emerald-200 rounded-lg text-sm text-emerald-700 flex items-center gap-2">
              <Check className="w-4 h-4" />
              Connection successful!
            </div>
          )}
        </div>

        {/* Footer */}
        <div className="flex items-center justify-between px-6 py-4 border-t border-slate-200 bg-slate-50">
          <button
            onClick={handleClear}
            className="px-3 py-2 text-sm text-slate-600 hover:text-slate-800 hover:bg-slate-200 rounded-lg transition-colors"
          >
            Clear All
          </button>
          <div className="flex items-center gap-3">
            <button
              onClick={handleTest}
              disabled={!isValid || testStatus === 'testing'}
              className="px-4 py-2 text-sm font-medium text-indigo-600 bg-indigo-50 hover:bg-indigo-100 disabled:opacity-50 disabled:cursor-not-allowed rounded-lg transition-colors"
            >
              {testStatus === 'testing' ? 'Testing...' : 'Test Connection'}
            </button>
            <button
              onClick={handleSave}
              disabled={!isValid}
              className="px-4 py-2 text-sm font-medium text-white bg-indigo-600 hover:bg-indigo-700 disabled:opacity-50 disabled:cursor-not-allowed rounded-lg transition-colors"
            >
              Save Settings
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
