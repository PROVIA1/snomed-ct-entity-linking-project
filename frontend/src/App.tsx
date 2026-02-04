import { useCallback, useState, useEffect, useMemo } from 'react';
import { NoteEditor } from './components/NoteEditor';
import { EntityDetailsPanel } from './components/EntityDetailsPanel';
import { ChatPanel } from './components/ChatPanel';
import { useAnalysis } from './hooks/useAnalysis';
import { exportAnnotations, downloadJson } from './utils/export';
import type { Entity, ChatAction } from './types';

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

  // Entities that need review (ambiguous or low/medium confidence)
  const needsReviewEntities = useMemo(() => {
    return entities.filter(e =>
      e.ambiguity.isAmbiguous ||
      e.ambiguity.confidence !== 'high' ||
      e.suggestions.length > 0
    );
  }, [entities]);

  // Reviewed entities (confirmed or skipped from needs-review list)
  const reviewedCount = useMemo(() => {
    return needsReviewEntities.filter(e => e.userSelection?.confirmed || e.userSelection).length;
  }, [needsReviewEntities]);

  // Auto-accepted entities (high confidence, not ambiguous)
  const autoAcceptedCount = useMemo(() => {
    return entities.filter(e =>
      !e.ambiguity.isAmbiguous &&
      e.ambiguity.confidence === 'high' &&
      e.suggestions.length === 0
    ).length;
  }, [entities]);

  // All done?
  const allReviewed = needsReviewEntities.length > 0 && reviewedCount >= needsReviewEntities.length;

  const handleEntityClick = useCallback((entity: Entity) => {
    setSelectedEntityId(entity.id);
  }, [setSelectedEntityId]);

  const loadSample = (sampleText: string) => {
    setText(sampleText);
    setShowSamples(false);
  };

  // Navigate through needs-review entities only
  const goToPreviousNeedsReview = useCallback(() => {
    if (needsReviewEntities.length === 0) return;

    const currentIndex = selectedEntity
      ? needsReviewEntities.findIndex(e => e.id === selectedEntity.id)
      : -1;

    const prevIndex = currentIndex <= 0
      ? needsReviewEntities.length - 1
      : currentIndex - 1;

    setSelectedEntityId(needsReviewEntities[prevIndex].id);
  }, [needsReviewEntities, selectedEntity, setSelectedEntityId]);

  const goToNextNeedsReview = useCallback(() => {
    if (needsReviewEntities.length === 0) return;

    const currentIndex = selectedEntity
      ? needsReviewEntities.findIndex(e => e.id === selectedEntity.id)
      : -1;

    const nextIndex = currentIndex >= needsReviewEntities.length - 1
      ? 0
      : currentIndex + 1;

    setSelectedEntityId(needsReviewEntities[nextIndex].id);
  }, [needsReviewEntities, selectedEntity, setSelectedEntityId]);

  // After confirming, auto-advance to next needs-review entity
  const handleConfirm = useCallback((entity: Entity) => {
    confirmEntity(entity);
    // Find next unreviewed entity
    const unreviewed = needsReviewEntities.filter(e =>
      e.id !== entity.id && !e.userSelection?.confirmed
    );
    if (unreviewed.length > 0) {
      setSelectedEntityId(unreviewed[0].id);
    }
  }, [confirmEntity, needsReviewEntities, setSelectedEntityId]);

  const handleSkip = useCallback((entity: Entity) => {
    skipEntity(entity);
    // Find next unreviewed entity
    const unreviewed = needsReviewEntities.filter(e =>
      e.id !== entity.id && !e.userSelection
    );
    if (unreviewed.length > 0) {
      setSelectedEntityId(unreviewed[0].id);
    }
  }, [skipEntity, needsReviewEntities, setSelectedEntityId]);

  // Export annotations
  const handleExport = useCallback(() => {
    const noteId = `note-${Date.now()}`;
    const data = exportAnnotations(noteId, text, entities);
    downloadJson(data, `annotations-${noteId}.json`);
  }, [text, entities]);

  // Handle chat actions
  const handleChatAction = useCallback((action: ChatAction) => {
    switch (action.type) {
      case 'replace_text': {
        // Replace text in the note (case-insensitive)
        const regex = new RegExp(action.find.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), 'gi');
        const newText = text.replace(regex, action.replace);
        if (newText !== text) {
          setText(newText);
        }
        break;
      }
      case 'select_entity': {
        setSelectedEntityId(action.entityId);
        break;
      }
      case 'confirm_all_high_confidence': {
        // Confirm all high-confidence entities
        entities.forEach(entity => {
          if (entity.ambiguity.confidence === 'high' &&
              !entity.ambiguity.isAmbiguous &&
              !entity.userSelection?.confirmed) {
            confirmEntity(entity);
          }
        });
        break;
      }
      case 'add_entity_type': {
        // This would require backend support - for now just log
        console.log('Add entity type requested:', action.entityType);
        break;
      }
    }
  }, [text, setText, setSelectedEntityId, entities, confirmEntity]);

  // Keyboard navigation
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLTextAreaElement || e.target instanceof HTMLInputElement) {
        return;
      }

      switch (e.key) {
        case 'ArrowLeft':
          e.preventDefault();
          goToPreviousNeedsReview();
          break;
        case 'ArrowRight':
          e.preventDefault();
          goToNextNeedsReview();
          break;
        case 'Enter':
          if (selectedEntity) {
            e.preventDefault();
            handleConfirm(selectedEntity);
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
  }, [goToPreviousNeedsReview, goToNextNeedsReview, selectedEntity, handleConfirm, setSelectedEntityId]);

  // Current position in needs-review list
  const currentReviewIndex = selectedEntity
    ? needsReviewEntities.findIndex(e => e.id === selectedEntity.id) + 1
    : 0;

  const isInReviewList = selectedEntity
    ? needsReviewEntities.some(e => e.id === selectedEntity.id)
    : false;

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
              {entities.length > 0 && (
                <button
                  onClick={handleExport}
                  className="px-3 py-1.5 text-sm bg-green-600 text-white rounded-lg hover:bg-green-700 flex items-center gap-1"
                >
                  <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-4l-4 4m0 0l-4-4m4 4V4" />
                  </svg>
                  Export JSON
                </button>
              )}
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
          {/* Left: Note Editor + Review Status (spans 2 columns on large screens) */}
          <div className="lg:col-span-2 flex flex-col gap-4">
            <div className="bg-white rounded-lg shadow-sm border border-gray-200 p-6">
              <NoteEditor
                text={text}
                entities={entities}
                selectedEntityId={selectedEntity?.id || null}
                onTextChange={setText}
                onEntityClick={handleEntityClick}
                isAnalyzing={isAnalyzing}
              />
            </div>

            {/* Review Progress & Navigation - below clinical note */}
            {entities.length > 0 && (
              <div className="bg-white rounded-lg shadow-sm border border-gray-200 p-4">
                <div className="flex flex-wrap items-center gap-4">
                  {/* Status summary */}
                  <div className="flex items-center gap-3">
                    <h3 className="font-medium text-gray-900">Review Status</h3>
                    {allReviewed && (
                      <span className="text-xs px-2 py-1 bg-green-100 text-green-800 rounded-full">
                        All reviewed
                      </span>
                    )}
                  </div>

                  <div className="flex items-center gap-3 text-sm">
                    <div className="flex items-center gap-1 px-2 py-1 bg-green-50 rounded">
                      <span className="text-green-800 font-medium">{autoAcceptedCount}</span>
                      <span className="text-green-600 text-xs">auto-accepted</span>
                    </div>
                    <div className="flex items-center gap-1 px-2 py-1 bg-amber-50 rounded">
                      <span className="text-amber-800 font-medium">{reviewedCount}/{needsReviewEntities.length}</span>
                      <span className="text-amber-600 text-xs">needs review</span>
                    </div>
                  </div>

                  {/* Navigation for needs-review entities */}
                  {needsReviewEntities.length > 0 && (
                    <div className="flex items-center gap-2 ml-auto">
                      <button
                        onClick={goToPreviousNeedsReview}
                        className="flex items-center gap-1 px-2 py-1 text-sm font-medium text-gray-700 bg-gray-100 rounded hover:bg-gray-200 transition-colors"
                        title="Previous (Left Arrow)"
                      >
                        <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M15 19l-7-7 7-7" />
                        </svg>
                      </button>
                      <span className="text-sm text-gray-600 min-w-[3rem] text-center">
                        {isInReviewList ? currentReviewIndex : '-'} / {needsReviewEntities.length}
                      </span>
                      <button
                        onClick={goToNextNeedsReview}
                        className="flex items-center gap-1 px-2 py-1 text-sm font-medium text-gray-700 bg-gray-100 rounded hover:bg-gray-200 transition-colors"
                        title="Next (Right Arrow)"
                      >
                        <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 5l7 7-7 7" />
                        </svg>
                      </button>
                    </div>
                  )}
                </div>

                {/* Horizontal list of entities needing review */}
                {needsReviewEntities.length > 0 && (
                  <div className="mt-3 pt-3 border-t border-gray-100">
                    <div className="flex flex-wrap gap-2">
                      {needsReviewEntities.map(entity => {
                        const isSelected = selectedEntity?.id === entity.id;
                        const isReviewed = entity.userSelection?.confirmed;
                        const isSkipped = entity.userSelection && !entity.userSelection.confirmed;

                        return (
                          <button
                            key={entity.id}
                            onClick={() => handleEntityClick(entity)}
                            className={`
                              px-2 py-1 rounded text-sm flex items-center gap-1 transition-colors
                              ${isSelected ? 'bg-blue-100 text-blue-900 ring-1 ring-blue-400' : 'bg-gray-50 hover:bg-gray-100'}
                              ${isReviewed ? 'opacity-50' : ''}
                            `}
                          >
                            <span>"{entity.mention}"</span>
                            {isReviewed && (
                              <svg className="w-3 h-3 text-green-600" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M5 13l4 4L19 7" />
                              </svg>
                            )}
                            {isSkipped && (
                              <span className="text-xs text-gray-400">-</span>
                            )}
                            {entity.ambiguity.isAmbiguous && !isReviewed && !isSkipped && (
                              <span className="text-xs text-amber-600">!</span>
                            )}
                          </button>
                        );
                      })}
                    </div>
                  </div>
                )}

                {needsReviewEntities.length === 0 && entities.length > 0 && (
                  <div className="mt-2 flex items-center gap-2 text-sm text-green-700">
                    <svg className="w-5 h-5 text-green-500" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z" />
                    </svg>
                    All entities have high confidence mappings!
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Right column */}
          <div className="lg:col-span-1 flex flex-col gap-4">
            {/* AI Chat Panel - at top */}
            <div className="flex-shrink-0">
              <ChatPanel
                noteText={text}
                entities={entities}
                onEntityClick={(entityId) => setSelectedEntityId(entityId)}
                onAction={handleChatAction}
              />
            </div>

            {/* Entity Details Panel */}
            <div className="flex-1 min-h-0">
              <EntityDetailsPanel
                entity={selectedEntity}
                noteText={text}
                onSelectCandidate={selectCandidate}
                onConfirm={handleConfirm}
                onSkip={handleSkip}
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
                <kbd className="px-1.5 py-0.5 text-xs bg-gray-100 border rounded">Arrows</kbd>
                <span className="ml-1">Navigate needs-review</span>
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
