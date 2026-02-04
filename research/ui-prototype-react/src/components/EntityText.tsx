import { useEffect, useRef, useState, useCallback } from 'react';
import { LinkedEntity, NOT_LINKED } from '../types';
import { Check, ChevronDown, GitBranch, Ban } from 'lucide-react';

interface EntityTextProps {
  text: string;
  entities: LinkedEntity[];
  annotations: Record<string, string>;
  activeEntityKey: string | null;
  onEntityClick: (key: string) => void;
  onConceptSelect: (entityKey: string, conceptId: string) => void;
  onViewHierarchy: (conceptId: string) => void;
}

function getEntityKey(entity: LinkedEntity) {
  return `${entity.start}_${entity.end}_${entity.mention}`;
}

function getEntityStyles(entityType: string) {
  const type = entityType.toLowerCase();
  if (type.includes('clinical') || type.includes('finding') || type.includes('disorder')) {
    return {
      base: 'bg-blue-50 border-blue-300 text-blue-800 hover:bg-blue-100',
      active: 'bg-blue-100 border-blue-500 ring-2 ring-blue-300',
      reviewed: 'bg-blue-50 border-blue-400',
    };
  }
  if (type.includes('body') || type.includes('structure')) {
    return {
      base: 'bg-purple-50 border-purple-300 text-purple-800 hover:bg-purple-100',
      active: 'bg-purple-100 border-purple-500 ring-2 ring-purple-300',
      reviewed: 'bg-purple-50 border-purple-400',
    };
  }
  if (type.includes('procedure')) {
    return {
      base: 'bg-emerald-50 border-emerald-300 text-emerald-800 hover:bg-emerald-100',
      active: 'bg-emerald-100 border-emerald-500 ring-2 ring-emerald-300',
      reviewed: 'bg-emerald-50 border-emerald-400',
    };
  }
  return {
    base: 'bg-slate-100 border-slate-300 text-slate-800 hover:bg-slate-200',
    active: 'bg-slate-200 border-slate-500 ring-2 ring-slate-300',
    reviewed: 'bg-slate-100 border-slate-400',
  };
}

function getScoreColor(score: number): string {
  if (score >= 0.85) return 'bg-emerald-500';
  if (score >= 0.70) return 'bg-amber-500';
  return 'bg-rose-500';
}

interface PopoverProps {
  entity: LinkedEntity;
  entityKey: string;
  annotations: Record<string, string>;
  onSelect: (conceptId: string) => void;
  onClose: () => void;
  onViewHierarchy: (conceptId: string) => void;
}

function ConceptPopover({ entity, entityKey, annotations, onSelect, onClose, onViewHierarchy }: PopoverProps) {
  const popoverRef = useRef<HTMLDivElement>(null);
  const [selectedIndex, setSelectedIndex] = useState(0);

  // Total options = candidates + 1 for "Not linked"
  const totalOptions = entity.candidates.length + 1;
  const notLinkedIndex = entity.candidates.length;

  const selectedConceptId = annotations[entityKey] || entity.candidates[0]?.conceptId;
  const isNotLinked = annotations[entityKey] === NOT_LINKED;

  // Find initial selected index
  useEffect(() => {
    if (isNotLinked) {
      setSelectedIndex(notLinkedIndex);
    } else {
      const idx = entity.candidates.findIndex(c => c.conceptId === selectedConceptId);
      if (idx >= 0) setSelectedIndex(idx);
    }
  }, [entity.candidates, selectedConceptId, isNotLinked, notLinkedIndex]);

  // Keyboard navigation
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'ArrowDown') {
        e.preventDefault();
        setSelectedIndex(prev => Math.min(prev + 1, totalOptions - 1));
      } else if (e.key === 'ArrowUp') {
        e.preventDefault();
        setSelectedIndex(prev => Math.max(prev - 1, 0));
      } else if (e.key === 'Enter') {
        e.preventDefault();
        if (selectedIndex === notLinkedIndex) {
          onSelect(NOT_LINKED);
        } else {
          const candidate = entity.candidates[selectedIndex];
          if (candidate) onSelect(candidate.conceptId);
        }
      } else if (e.key === 'g' || e.key === 'G') {
        // 'g' to view graph/hierarchy
        e.preventDefault();
        if (selectedIndex < entity.candidates.length) {
          const candidate = entity.candidates[selectedIndex];
          if (candidate) onViewHierarchy(candidate.conceptId);
        }
      } else if (e.key === 'n' || e.key === 'N') {
        // 'n' to mark as not linked
        e.preventDefault();
        onSelect(NOT_LINKED);
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [entity.candidates, selectedIndex, onSelect, onViewHierarchy, totalOptions, notLinkedIndex]);

  // Click outside to close
  useEffect(() => {
    const handleClickOutside = (e: MouseEvent) => {
      if (popoverRef.current && !popoverRef.current.contains(e.target as Node)) {
        onClose();
      }
    };

    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, [onClose]);

  return (
    <div
      ref={popoverRef}
      className="absolute z-50 top-full left-0 mt-2 w-96 bg-white rounded-xl shadow-xl border border-slate-200 overflow-hidden animate-in"
      style={{ maxHeight: '360px' }}
    >
      {/* Header */}
      <div className="px-3 py-2 bg-slate-50 border-b border-slate-100">
        <div className="flex items-center justify-between">
          <span className="text-xs font-medium text-slate-500 uppercase tracking-wide">
            {entity.entityType}
          </span>
          <span className="text-xs text-slate-400">
            {entity.candidates.length} candidates
          </span>
        </div>
      </div>

      {/* Candidates */}
      <div className="overflow-y-auto" style={{ maxHeight: '280px' }}>
        {entity.candidates.map((candidate, idx) => {
          const isSelected = candidate.conceptId === selectedConceptId && !isNotLinked;
          const isHighlighted = idx === selectedIndex;

          return (
            <div
              key={candidate.conceptId}
              onMouseEnter={() => setSelectedIndex(idx)}
              className={`border-b border-slate-50 transition-colors ${
                isHighlighted ? 'bg-blue-50' : 'hover:bg-slate-50'
              }`}
            >
              <div className="flex items-stretch">
                {/* Main clickable area */}
                <button
                  onClick={() => onSelect(candidate.conceptId)}
                  className="flex-1 text-left px-3 py-2.5"
                >
                  <div className="flex items-start gap-3">
                    {/* Score bar */}
                    <div className="flex-shrink-0 w-10 pt-1">
                      <div className="h-1.5 bg-slate-100 rounded-full overflow-hidden">
                        <div
                          className={`h-full ${getScoreColor(candidate.score)} transition-all`}
                          style={{ width: `${candidate.score * 100}%` }}
                        />
                      </div>
                      <span className="text-xs text-slate-500 mt-0.5 block text-center">
                        {(candidate.score * 100).toFixed(0)}%
                      </span>
                    </div>

                    {/* Content */}
                    <div className="flex-1 min-w-0">
                      <div className="flex items-center gap-2">
                        <span className="font-medium text-slate-800 text-sm">
                          {candidate.term}
                        </span>
                        {isSelected && (
                          <Check className="w-4 h-4 text-blue-600 flex-shrink-0" />
                        )}
                      </div>
                      <p className="text-xs text-slate-500 truncate mt-0.5">
                        {candidate.conceptId} · {candidate.fsn}
                      </p>
                    </div>
                  </div>
                </button>

                {/* Hierarchy button */}
                <button
                  onClick={(e) => {
                    e.stopPropagation();
                    onViewHierarchy(candidate.conceptId);
                  }}
                  className="px-3 flex items-center justify-center hover:bg-blue-100 border-l border-slate-100 transition-colors group"
                  title="View SNOMED hierarchy"
                >
                  <GitBranch className="w-4 h-4 text-slate-400 group-hover:text-blue-600" />
                </button>
              </div>
            </div>
          );
        })}

        {/* Not linked option */}
        <div
          onMouseEnter={() => setSelectedIndex(notLinkedIndex)}
          className={`border-t border-slate-200 transition-colors ${
            selectedIndex === notLinkedIndex ? 'bg-rose-50' : 'hover:bg-slate-50'
          }`}
        >
          <button
            onClick={() => onSelect(NOT_LINKED)}
            className="w-full text-left px-3 py-2.5 flex items-center gap-3"
          >
            <div className="flex-shrink-0 w-10 flex justify-center">
              <Ban className="w-4 h-4 text-rose-400" />
            </div>
            <div className="flex-1 min-w-0">
              <div className="flex items-center gap-2">
                <span className="font-medium text-slate-600 text-sm">
                  Not a medical concept
                </span>
                {isNotLinked && (
                  <Check className="w-4 h-4 text-rose-600 flex-shrink-0" />
                )}
              </div>
              <p className="text-xs text-slate-400 mt-0.5">
                Mark this mention as not linked to SNOMED CT
              </p>
            </div>
          </button>
        </div>
      </div>

      {/* Footer hint */}
      <div className="px-3 py-2 bg-slate-50 border-t border-slate-100 text-xs text-slate-400 flex gap-3 flex-wrap">
        <span><kbd className="px-1 bg-white rounded border">↑↓</kbd> navigate</span>
        <span><kbd className="px-1 bg-white rounded border">↵</kbd> select</span>
        <span><kbd className="px-1 bg-white rounded border">g</kbd> graph</span>
        <span><kbd className="px-1 bg-white rounded border">n</kbd> not linked</span>
        <span><kbd className="px-1 bg-white rounded border">esc</kbd> close</span>
      </div>
    </div>
  );
}

export function EntityText({
  text,
  entities,
  annotations,
  activeEntityKey,
  onEntityClick,
  onConceptSelect,
  onViewHierarchy,
}: EntityTextProps) {
  // Build segments
  const segments: Array<{ type: 'text' | 'entity'; content: string; entity?: LinkedEntity }> = [];
  const sortedEntities = [...entities].sort((a, b) => a.start - b.start);

  let lastEnd = 0;
  for (const entity of sortedEntities) {
    if (entity.start > lastEnd) {
      segments.push({ type: 'text', content: text.slice(lastEnd, entity.start) });
    }
    segments.push({ type: 'entity', content: entity.mention, entity });
    lastEnd = entity.end;
  }
  if (lastEnd < text.length) {
    segments.push({ type: 'text', content: text.slice(lastEnd) });
  }

  const handleClose = useCallback(() => {
    onEntityClick('');
  }, [onEntityClick]);

  return (
    <div className="text-xl leading-loose p-6 bg-white rounded-xl border border-slate-200 shadow-sm">
      {segments.map((segment, i) => {
        if (segment.type === 'text') {
          return <span key={i}>{segment.content}</span>;
        }

        const entity = segment.entity!;
        const key = getEntityKey(entity);
        const styles = getEntityStyles(entity.entityType);
        const isActive = activeEntityKey === key;
        const annotation = annotations[key];
        const isReviewed = !!annotation;
        const isNotLinked = annotation === NOT_LINKED;

        return (
          <span key={i} className="relative inline-block">
            <button
              onClick={() => onEntityClick(isActive ? '' : key)}
              className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md border text-base font-medium transition-all ${
                isNotLinked
                  ? 'bg-rose-50 border-rose-300 text-rose-600 line-through'
                  : isActive ? styles.active : isReviewed ? styles.reviewed : styles.base
              }`}
            >
              {segment.content}
              {isNotLinked && <Ban className="w-3.5 h-3.5 text-rose-500" />}
              {isReviewed && !isNotLinked && <Check className="w-3.5 h-3.5 text-emerald-600" />}
              <ChevronDown className={`w-3.5 h-3.5 opacity-50 transition-transform ${isActive ? 'rotate-180' : ''}`} />
            </button>

            {/* Inline popover */}
            {isActive && entity.candidates.length > 0 && (
              <ConceptPopover
                entity={entity}
                entityKey={key}
                annotations={annotations}
                onSelect={(conceptId) => onConceptSelect(key, conceptId)}
                onClose={handleClose}
                onViewHierarchy={onViewHierarchy}
              />
            )}
          </span>
        );
      })}
    </div>
  );
}
