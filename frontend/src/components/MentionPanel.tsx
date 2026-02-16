import { useState, useEffect, useRef } from 'react';
import { X, Check, Ban, GitBranch, Quote, ArrowLeft, ArrowRight, GripVertical, HelpCircle } from 'lucide-react';
import { LinkedEntity, NOT_LINKED, NONE_MATCH, SNOMEDCandidate, isAmbiguous } from '../types';
import { LLMExplanationPanel } from './LLMExplanation';
import { EmbeddedGraph } from './EmbeddedGraph';

const DEFAULT_PANEL_WIDTH = 520;
const MIN_PANEL_WIDTH = 400;
const MAX_PANEL_WIDTH = 900;

interface MentionPanelProps {
  entity: LinkedEntity | null;
  entityKey: string | null;
  noteText: string;
  annotation: string | undefined;
  onSelect: (conceptId: string) => void;
  onClose: () => void;
  onNext: () => void;
  onPrevious: () => void;
  hasNext: boolean;
  hasPrevious: boolean;
  currentIndex: number;
  totalCount: number;
  onWidthChange?: (width: number) => void;
}

type TabType = 'candidates' | 'hierarchy';

/**
 * Color for an individual candidate's score.
 * Granular tiers in the 90s range where most scores fall.
 */
function getScoreTextColor(score: number): string {
  // Fine-grained tiers in the 90s
  if (score >= 0.98) return 'text-emerald-600';  // 98-100%
  if (score >= 0.96) return 'text-emerald-500';  // 96-98%
  if (score >= 0.94) return 'text-teal-500';     // 94-96%
  if (score >= 0.92) return 'text-cyan-600';     // 92-94%
  if (score >= 0.90) return 'text-sky-600';      // 90-92%
  // Coarser tiers below 90%
  if (score >= 0.80) return 'text-amber-500';    // 80-90%
  if (score >= 0.60) return 'text-orange-500';   // 60-80%
  return 'text-rose-600';                         // <60%
}

function ContextPreview({ text, start, end, mention }: { text: string; start: number; end: number; mention: string }) {
  const contextBefore = text.slice(Math.max(0, start - 100), start);
  const contextAfter = text.slice(end, Math.min(text.length, end + 100));

  return (
    <div className="bg-slate-50 rounded-lg p-3 text-sm">
      <div className="flex items-start gap-2">
        <Quote className="w-4 h-4 text-slate-400 mt-0.5 flex-shrink-0" />
        <p className="text-slate-600 leading-relaxed">
          <span className="text-slate-400">...</span>
          {contextBefore}
          <mark className="bg-yellow-200 text-slate-800 px-0.5 rounded font-medium">{mention}</mark>
          {contextAfter}
          <span className="text-slate-400">...</span>
        </p>
      </div>
    </div>
  );
}

function CandidateCard({
  candidate,
  isSelected,
  isHighlighted,
  onSelect,
  onViewHierarchy,
  index,
}: {
  candidate: SNOMEDCandidate;
  isSelected: boolean;
  isHighlighted: boolean;
  onSelect: () => void;
  onViewHierarchy: () => void;
  index: number;
}) {
  return (
    <div
      className={`group rounded-lg border-2 transition-all ${
        isSelected
          ? 'border-blue-500 bg-blue-50'
          : isHighlighted
          ? 'border-slate-300 bg-slate-50'
          : 'border-transparent bg-white hover:bg-slate-50'
      }`}
    >
      <div className="flex items-stretch">
        {/* Main clickable area */}
        <button
          onClick={onSelect}
          className="flex-1 text-left p-3"
        >
          <div className="flex items-start gap-3">
            {/* Rank & Score */}
            <div className="flex-shrink-0 w-12 text-center">
              <div className={`text-lg font-bold ${getScoreTextColor(candidate.score)}`}>
                {(candidate.score * 100).toFixed(1)}%
              </div>
              <div className="text-xs text-slate-400">#{index + 1}</div>
            </div>

            {/* Content */}
            <div className="flex-1 min-w-0">
              <div className="flex items-center gap-2">
                <span className="font-medium text-slate-800">
                  {candidate.term}
                </span>
                {isSelected && (
                  <Check className="w-4 h-4 text-blue-600 flex-shrink-0" />
                )}
              </div>
              <div className="flex items-center gap-2 mt-1">
                <span className="text-xs font-mono text-slate-400">
                  {candidate.conceptId}
                </span>
                <span className="text-xs text-slate-300">·</span>
                <span className="text-xs text-slate-500">
                  {candidate.semanticTag}
                </span>
              </div>
              <p className="text-xs text-slate-500 mt-1 line-clamp-2">
                {candidate.fsn}
              </p>
            </div>
          </div>
        </button>

        {/* Hierarchy button */}
        <button
          onClick={onViewHierarchy}
          className="px-3 flex items-center justify-center border-l border-slate-100 hover:bg-blue-50 transition-colors"
          title="View hierarchy"
        >
          <GitBranch className="w-4 h-4 text-slate-400 group-hover:text-blue-600" />
        </button>
      </div>
    </div>
  );
}

export function MentionPanel({
  entity,
  entityKey,
  noteText,
  annotation,
  onSelect,
  onClose,
  onNext,
  onPrevious,
  hasNext,
  hasPrevious,
  currentIndex,
  totalCount,
  onWidthChange,
}: MentionPanelProps) {
  const [activeTab, setActiveTab] = useState<TabType>('candidates');
  const [hierarchyConceptId, setHierarchyConceptId] = useState<string | null>(null);
  const [highlightedIndex, setHighlightedIndex] = useState(0);
  const [panelWidth, setPanelWidth] = useState(DEFAULT_PANEL_WIDTH);
  const [isResizing, setIsResizing] = useState(false);
  const resizeStartX = useRef(0);
  const resizeStartWidth = useRef(DEFAULT_PANEL_WIDTH);

  // Handle resize
  useEffect(() => {
    if (!isResizing) return;

    const handleMouseMove = (e: MouseEvent) => {
      const deltaX = resizeStartX.current - e.clientX;
      const newWidth = Math.max(MIN_PANEL_WIDTH, Math.min(MAX_PANEL_WIDTH, resizeStartWidth.current + deltaX));
      setPanelWidth(newWidth);
      onWidthChange?.(newWidth);
    };

    const handleMouseUp = () => {
      setIsResizing(false);
    };

    document.addEventListener('mousemove', handleMouseMove);
    document.addEventListener('mouseup', handleMouseUp);
    document.body.style.cursor = 'ew-resize';
    document.body.style.userSelect = 'none';

    return () => {
      document.removeEventListener('mousemove', handleMouseMove);
      document.removeEventListener('mouseup', handleMouseUp);
      document.body.style.cursor = '';
      document.body.style.userSelect = '';
    };
  }, [isResizing, onWidthChange]);

  // Notify parent of width changes
  useEffect(() => {
    if (entity) {
      onWidthChange?.(panelWidth);
    } else {
      onWidthChange?.(0);
    }
  }, [entity, panelWidth, onWidthChange]);

  // Reset state when entity changes
  useEffect(() => {
    setActiveTab('candidates');
    setHighlightedIndex(0);
    // Auto-set hierarchy to first/selected candidate
    if (entity && entity.candidates.length > 0) {
      const selected = annotation && annotation !== NOT_LINKED ? annotation : entity.candidates[0]?.conceptId;
      setHierarchyConceptId(selected || null);
    } else {
      setHierarchyConceptId(null);
    }
  }, [entityKey, entity, annotation]);

  const startResize = (e: React.MouseEvent) => {
    e.preventDefault();
    resizeStartX.current = e.clientX;
    resizeStartWidth.current = panelWidth;
    setIsResizing(true);
  };

  // Get selected concept
  const isNotLinked = annotation === NOT_LINKED;
  const isNoneMatch = annotation === NONE_MATCH;
  const selectedConceptId = (isNotLinked || isNoneMatch) ? null : (annotation || entity?.candidates[0]?.conceptId);

  // Keyboard navigation
  useEffect(() => {
    if (!entity) return;

    const handleKeyDown = (e: KeyboardEvent) => {
      const totalOptions = entity.candidates.length + 2; // +2 for "not linked" and "none match"

      switch (e.key) {
        case 'ArrowDown':
        case 'j':
          e.preventDefault();
          setHighlightedIndex(prev => Math.min(prev + 1, totalOptions - 1));
          break;
        case 'ArrowUp':
        case 'k':
          e.preventDefault();
          setHighlightedIndex(prev => Math.max(prev - 1, 0));
          break;
        case 'Enter':
          e.preventDefault();
          if (highlightedIndex === entity.candidates.length) {
            onSelect(NONE_MATCH);
          } else if (highlightedIndex === entity.candidates.length + 1) {
            onSelect(NOT_LINKED);
          } else {
            onSelect(entity.candidates[highlightedIndex].conceptId);
          }
          break;
        case 'h':
          e.preventDefault();
          if (highlightedIndex < entity.candidates.length) {
            setHierarchyConceptId(entity.candidates[highlightedIndex].conceptId);
            setActiveTab('hierarchy');
          }
          break;
        case 'n':
          e.preventDefault();
          onSelect(NOT_LINKED);
          break;
        case 'Tab':
          e.preventDefault();
          if (e.shiftKey) {
            if (hasPrevious) onPrevious();
          } else {
            if (hasNext) onNext();
          }
          break;
        case 'Escape':
          e.preventDefault();
          if (activeTab === 'hierarchy') {
            setActiveTab('candidates');
          } else {
            onClose();
          }
          break;
        case '1':
        case '2':
        case '3':
        case '4':
        case '5':
          e.preventDefault();
          const idx = parseInt(e.key) - 1;
          if (idx < entity.candidates.length) {
            onSelect(entity.candidates[idx].conceptId);
          }
          break;
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [entity, highlightedIndex, activeTab, onSelect, onClose, onNext, onPrevious, hasNext, hasPrevious]);

  if (!entity || !entityKey) {
    return null;
  }

  const handleViewHierarchy = (conceptId: string) => {
    setHierarchyConceptId(conceptId);
    setActiveTab('hierarchy');
  };

  const ambiguous = isAmbiguous(entity.candidates);

  return (
    <div
      className="fixed top-0 right-0 h-full bg-white border-l border-slate-200 shadow-xl z-50 flex flex-col"
      style={{ width: panelWidth }}
    >
      {/* Resize handle */}
      <div
        className="absolute left-0 top-0 bottom-0 w-3 cursor-ew-resize hover:bg-blue-500/20 active:bg-blue-500/30 transition-colors z-10 flex items-center justify-center group"
        onMouseDown={startResize}
        title="Drag to resize"
      >
        <GripVertical className="w-3 h-3 text-slate-300 group-hover:text-blue-500 opacity-0 group-hover:opacity-100 transition-opacity" />
      </div>
      {/* Header */}
      <div className="flex-shrink-0 border-b border-slate-200">
        <div className="flex items-center justify-between px-4 py-3">
          <div className="flex items-center gap-3">
            <h2 className="font-semibold text-slate-800">Review Mention</h2>
            <span className="text-xs text-slate-400">
              {currentIndex + 1} of {totalCount}
            </span>
            {ambiguous && (
              <span className="px-2 py-0.5 text-xs font-medium bg-amber-100 text-amber-700 rounded">
                Ambiguous
              </span>
            )}
          </div>
          <div className="flex items-center gap-1">
            <button
              onClick={onPrevious}
              disabled={!hasPrevious}
              className="p-1.5 text-slate-400 hover:text-slate-600 hover:bg-slate-100 disabled:opacity-30 disabled:cursor-not-allowed rounded transition-colors"
              title="Previous (Shift+Tab)"
            >
              <ArrowLeft className="w-4 h-4" />
            </button>
            <button
              onClick={onNext}
              disabled={!hasNext}
              className="p-1.5 text-slate-400 hover:text-slate-600 hover:bg-slate-100 disabled:opacity-30 disabled:cursor-not-allowed rounded transition-colors"
              title="Next (Tab)"
            >
              <ArrowRight className="w-4 h-4" />
            </button>
            <button
              onClick={onClose}
              className="p-1.5 text-slate-400 hover:text-slate-600 hover:bg-slate-100 rounded transition-colors ml-2"
              title="Close (Esc)"
            >
              <X className="w-5 h-5" />
            </button>
          </div>
        </div>

        {/* Mention info */}
        <div className="px-4 pb-3">
          <div className="flex items-center gap-2 mb-2">
            <span className="text-xl font-bold text-slate-800">"{entity.mention}"</span>
            <span className="px-2 py-0.5 text-xs font-medium bg-slate-100 text-slate-600 rounded">
              {entity.entityType}
            </span>
          </div>
          <ContextPreview
            text={noteText}
            start={entity.start}
            end={entity.end}
            mention={entity.mention}
          />
        </div>

        {/* Tabs */}
        <div className="flex border-t border-slate-100">
          <button
            onClick={() => setActiveTab('candidates')}
            className={`flex-1 px-4 py-2 text-sm font-medium border-b-2 transition-colors ${
              activeTab === 'candidates'
                ? 'border-blue-500 text-blue-600'
                : 'border-transparent text-slate-500 hover:text-slate-700'
            }`}
          >
            Candidates ({entity.candidates.length})
          </button>
          <button
            onClick={() => setActiveTab('hierarchy')}
            className={`flex-1 px-4 py-2 text-sm font-medium border-b-2 transition-colors ${
              activeTab === 'hierarchy'
                ? 'border-blue-500 text-blue-600'
                : 'border-transparent text-slate-500 hover:text-slate-700'
            }`}
          >
            <span className="flex items-center justify-center gap-1.5">
              <GitBranch className="w-4 h-4" />
              Hierarchy
            </span>
          </button>
        </div>
      </div>

      {/* Content */}
      <div className="flex-1 overflow-y-auto">
        {activeTab === 'candidates' && (
          <div className="p-4 space-y-4">
            {/* Candidates list */}
            <div className="space-y-2">
              {entity.candidates.map((candidate, idx) => (
                <CandidateCard
                  key={candidate.conceptId}
                  candidate={candidate}
                  isSelected={candidate.conceptId === selectedConceptId}
                  isHighlighted={idx === highlightedIndex}
                  onSelect={() => onSelect(candidate.conceptId)}
                  onViewHierarchy={() => handleViewHierarchy(candidate.conceptId)}
                  index={idx}
                />
              ))}

              {/* Concept missing option */}
              <div
                className={`rounded-lg border-2 transition-all ${
                  isNoneMatch
                    ? 'border-amber-500 bg-amber-50'
                    : highlightedIndex === entity.candidates.length
                    ? 'border-slate-300 bg-slate-50'
                    : 'border-transparent bg-white hover:bg-slate-50'
                }`}
              >
                <button
                  onClick={() => onSelect(NONE_MATCH)}
                  className="w-full text-left p-3 flex items-center gap-3"
                >
                  <div className="flex-shrink-0 w-12 flex justify-center">
                    <HelpCircle className={`w-5 h-5 ${isNoneMatch ? 'text-amber-500' : 'text-slate-400'}`} />
                  </div>
                  <div className="flex-1">
                    <div className="flex items-center gap-2">
                      <span className={`font-medium ${isNoneMatch ? 'text-amber-700' : 'text-slate-600'}`}>
                        Correct concept not listed
                      </span>
                      {isNoneMatch && (
                        <Check className="w-4 h-4 text-amber-600" />
                      )}
                    </div>
                    <p className="text-xs text-slate-400 mt-0.5">
                      The right SNOMED concept exists but isn't in these candidates
                    </p>
                  </div>
                </button>
              </div>

              {/* Not linked option */}
              <div
                className={`rounded-lg border-2 transition-all ${
                  isNotLinked
                    ? 'border-rose-500 bg-rose-50'
                    : highlightedIndex === entity.candidates.length + 1
                    ? 'border-slate-300 bg-slate-50'
                    : 'border-transparent bg-white hover:bg-slate-50'
                }`}
              >
                <button
                  onClick={() => onSelect(NOT_LINKED)}
                  className="w-full text-left p-3 flex items-center gap-3"
                >
                  <div className="flex-shrink-0 w-12 flex justify-center">
                    <Ban className={`w-5 h-5 ${isNotLinked ? 'text-rose-500' : 'text-slate-400'}`} />
                  </div>
                  <div className="flex-1">
                    <div className="flex items-center gap-2">
                      <span className={`font-medium ${isNotLinked ? 'text-rose-700' : 'text-slate-600'}`}>
                        Not a medical concept
                      </span>
                      {isNotLinked && (
                        <Check className="w-4 h-4 text-rose-600" />
                      )}
                    </div>
                    <p className="text-xs text-slate-400 mt-0.5">
                      This mention shouldn't be linked to SNOMED CT
                    </p>
                  </div>
                </button>
              </div>
            </div>

            {/* AI Analysis */}
            <div className="pt-2">
              <LLMExplanationPanel
                entity={entity}
                noteText={noteText}
                entityKey={entityKey}
                onSelectConcept={onSelect}
              />
            </div>
          </div>
        )}

        {activeTab === 'hierarchy' && (
          <div className="h-full">
            {hierarchyConceptId ? (
              <EmbeddedGraph
                conceptId={hierarchyConceptId}
                onNavigate={setHierarchyConceptId}
                onSelect={(conceptId) => {
                  onSelect(conceptId);
                  setActiveTab('candidates');
                }}
                containerWidth={panelWidth}
              />
            ) : (
              <div className="flex flex-col items-center justify-center h-64 text-slate-400">
                <GitBranch className="w-12 h-12 mb-3" />
                <p className="text-sm">Select a candidate and press 'h' to view hierarchy</p>
                <p className="text-xs mt-1">Or click the branch icon next to a candidate</p>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Footer with keyboard hints */}
      <div className="flex-shrink-0 px-4 py-2 bg-slate-50 border-t border-slate-200 text-xs text-slate-400 flex flex-wrap gap-x-4 gap-y-1">
        <span><kbd className="px-1 bg-white rounded border">↑↓</kbd> navigate</span>
        <span><kbd className="px-1 bg-white rounded border">↵</kbd> select</span>
        <span><kbd className="px-1 bg-white rounded border">1-5</kbd> quick select</span>
        <span><kbd className="px-1 bg-white rounded border">h</kbd> hierarchy</span>
        <span><kbd className="px-1 bg-white rounded border">n</kbd> not linked</span>
        <span><kbd className="px-1 bg-white rounded border">Tab</kbd> next mention</span>
      </div>
    </div>
  );
}
