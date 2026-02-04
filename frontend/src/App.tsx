import { useCallback, useState, useEffect } from 'react';
import { NoteEditor } from './components/NoteEditor';
import { EntityDetailsPanel } from './components/EntityDetailsPanel';
import { SuggestionsPanel } from './components/SuggestionsPanel';
import { useAnalysis } from './hooks/useAnalysis';
import type { Entity } from './types';

// Sample clinical notes for demo
const SAMPLE_NOTES = [
  {
    title: 'Sample 1: General Visit',
    text: `Chief Complaint: Patient presents with chest pain and shortness of breath for 3 days.

History of Present Illness: 65-year-old male with history of diabetes and hypertension presents with intermittent chest pain radiating to left arm. Associated symptoms include dyspnea on exertion and diaphoresis.

Past Medical History:
- Diabetes mellitus
- Hypertension
- COPD

Medications on Admission:
- Metformin 500mg BID
- Lisinopril 10mg daily

Assessment and Plan:
1. Chest pain - rule out MI, will order EKG and troponins
2. Shortness of breath - likely multifactorial, consider CHF vs COPD exacerbation`
  },
  {
    title: 'Sample 2: Post-Op Note',
    text: `Major Surgical or Invasive Procedure: Appendectomy

Brief Hospital Course: Patient underwent successful appendectomy for acute appendicitis. Post-operative course was uncomplicated.

Discharge Diagnosis:
- Acute appendicitis
- Fever
- Abdominal pain

Discharge Condition: Stable, afebrile`
  },
  {
    title: 'Sample 3: Ambiguous Terms',
    text: `Patient has pain and reports symptoms. History of disease and disorder.

The SOB is worsening. Patient also has DM and HTN.

Examination of the heart and lungs was normal.`
  }
];

function App() {
  const {
    text,
    setText,
    entities,
    selectedEntity,
    setSelectedEntityId,
    isAnalyzing,
    selectCandidate,
    confirmEntity,
    skipEntity,
    error
  } = useAnalysis({ debounceMs: 800, autoAnalyze: true });

  const [showSamples, setShowSamples] = useState(true);

  const handleEntityClick = useCallback((entity: Entity) => {
    setSelectedEntityId(entity.id);
  }, [setSelectedEntityId]);

  const loadSample = (sampleText: string) => {
    setText(sampleText);
    setShowSamples(false);
  };

  // Navigate to previous entity
  const goToPreviousEntity = useCallback(() => {
    if (entities.length === 0) return;

    const currentIndex = selectedEntity
      ? entities.findIndex(e => e.id === selectedEntity.id)
      : -1;

    const prevIndex = currentIndex <= 0
      ? entities.length - 1
      : currentIndex - 1;

    setSelectedEntityId(entities[prevIndex].id);
  }, [entities, selectedEntity, setSelectedEntityId]);

  // Navigate to next entity
  const goToNextEntity = useCallback(() => {
    if (entities.length === 0) return;

    const currentIndex = selectedEntity
      ? entities.findIndex(e => e.id === selectedEntity.id)
      : -1;

    const nextIndex = currentIndex >= entities.length - 1
      ? 0
      : currentIndex + 1;

    setSelectedEntityId(entities[nextIndex].id);
  }, [entities, selectedEntity, setSelectedEntityId]);

  // Keyboard navigation
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      // Don't capture if user is typing in textarea
      if (e.target instanceof HTMLTextAreaElement || e.target instanceof HTMLInputElement) {
        return;
      }

      switch (e.key) {
        case 'ArrowLeft':
          e.preventDefault();
          goToPreviousEntity();
          break;
        case 'ArrowRight':
          e.preventDefault();
          goToNextEntity();
          break;
        case 'Enter':
          if (selectedEntity) {
            e.preventDefault();
            confirmEntity(selectedEntity);
          }
          break;
        case 'Escape':
          e.preventDefault();
          setSelectedEntityId(null);
          break;
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [goToPreviousEntity, goToNextEntity, selectedEntity, confirmEntity, setSelectedEntityId]);

  // Calculate current position for display
  const currentEntityIndex = selectedEntity
    ? entities.findIndex(e => e.id === selectedEntity.id) + 1
    : 0;

  return (
    <div className="min-h-screen bg-gray-100">
      {/* Header */}
      <header className="bg-white shadow-sm border-b border-gray-200">
        <div className="max-w-7xl mx-auto px-4 py-4 sm:px-6 lg:px-8">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-3">
              <div className="w-10 h-10 bg-blue-600 rounded-lg flex items-center justify-center">
                <svg className="w-6 h-6 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z" />
                </svg>
              </div>
              <div>
                <h1 className="text-xl font-bold text-gray-900">SNOMED CT Entity Linker</h1>
                <p className="text-sm text-gray-500">Clinical note annotation tool</p>
              </div>
            </div>
            <div className="flex items-center gap-4">
              <button
                onClick={() => setShowSamples(!showSamples)}
                className="text-sm text-blue-600 hover:text-blue-800"
              >
                {showSamples ? 'Hide Samples' : 'Load Sample Note'}
              </button>
              <button
                onClick={() => {
                  setText('');
                  setSelectedEntityId(null);
                }}
                className="px-3 py-1.5 text-sm border border-gray-300 rounded-lg hover:bg-gray-50"
              >
                Clear
              </button>
            </div>
          </div>
        </div>
      </header>

      {/* Sample Notes Dropdown */}
      {showSamples && !text && (
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-4">
          <div className="bg-blue-50 border border-blue-200 rounded-lg p-4">
            <h3 className="font-medium text-blue-900 mb-3">Load a sample note to get started:</h3>
            <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
              {SAMPLE_NOTES.map((sample, idx) => (
                <button
                  key={idx}
                  onClick={() => loadSample(sample.text)}
                  className="text-left p-3 bg-white border border-blue-200 rounded-lg hover:border-blue-400 hover:shadow-sm transition-all"
                >
                  <span className="font-medium text-gray-900">{sample.title}</span>
                  <p className="text-sm text-gray-500 mt-1 line-clamp-2">
                    {sample.text.substring(0, 80)}...
                  </p>
                </button>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* Error banner */}
      {error && (
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-4">
          <div className="bg-red-50 border border-red-200 rounded-lg p-4 text-red-800">
            <strong>Error:</strong> {error}
          </div>
        </div>
      )}

      {/* Main Content */}
      <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-6">
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Left: Note Editor (spans 2 columns on large screens) */}
          <div className="lg:col-span-2">
            <div className="bg-white rounded-lg shadow-sm border border-gray-200 p-6 h-full">
              <NoteEditor
                text={text}
                entities={entities}
                selectedEntityId={selectedEntity?.id || null}
                onTextChange={setText}
                onEntityClick={handleEntityClick}
                isAnalyzing={isAnalyzing}
              />
            </div>
          </div>

          {/* Right: Entity Details + Suggestions (stacked in right column) */}
          <div className="lg:col-span-1 flex flex-col gap-4">
            {/* Navigation controls */}
            {entities.length > 0 && (
              <div className="bg-white rounded-lg shadow-sm border border-gray-200 p-3">
                <div className="flex items-center justify-between">
                  <button
                    onClick={goToPreviousEntity}
                    className="flex items-center gap-1 px-3 py-1.5 text-sm font-medium text-gray-700 bg-gray-100 rounded-lg hover:bg-gray-200 transition-colors"
                    title="Previous entity (Left Arrow)"
                  >
                    <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M15 19l-7-7 7-7" />
                    </svg>
                    Prev
                  </button>

                  <span className="text-sm text-gray-600">
                    {currentEntityIndex} / {entities.length}
                  </span>

                  <button
                    onClick={goToNextEntity}
                    className="flex items-center gap-1 px-3 py-1.5 text-sm font-medium text-gray-700 bg-gray-100 rounded-lg hover:bg-gray-200 transition-colors"
                    title="Next entity (Right Arrow)"
                  >
                    Next
                    <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 5l7 7-7 7" />
                    </svg>
                  </button>
                </div>
                <p className="text-xs text-gray-400 text-center mt-2">
                  Use arrow keys to navigate, Enter to confirm
                </p>
              </div>
            )}

            {/* Entity Details Panel */}
            <div className="flex-shrink-0">
              <EntityDetailsPanel
                entity={selectedEntity}
                noteText={text}
                onSelectCandidate={selectCandidate}
                onConfirm={confirmEntity}
                onSkip={skipEntity}
              />
            </div>

            {/* Suggestions Panel - now in right column */}
            <div className="flex-1 min-h-0">
              <SuggestionsPanel
                entities={entities}
                onEntityClick={handleEntityClick}
              />
            </div>
          </div>
        </div>
      </main>

      {/* Footer */}
      <footer className="bg-white border-t border-gray-200 mt-8">
        <div className="max-w-7xl mx-auto px-4 py-4 sm:px-6 lg:px-8">
          <div className="flex items-center justify-between text-sm text-gray-500">
            <span>SNOMED CT Entity Linking Tool - Prototype</span>
            <div className="flex items-center gap-4">
              <span className="hidden sm:inline">
                <kbd className="px-1.5 py-0.5 text-xs bg-gray-100 border rounded">←</kbd>
                <kbd className="px-1.5 py-0.5 text-xs bg-gray-100 border rounded ml-1">→</kbd>
                <span className="ml-1">Navigate</span>
              </span>
              <span className="hidden sm:inline">
                <kbd className="px-1.5 py-0.5 text-xs bg-gray-100 border rounded">Enter</kbd>
                <span className="ml-1">Confirm</span>
              </span>
            </div>
          </div>
        </div>
      </footer>
    </div>
  );
}

export default App;
