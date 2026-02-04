import React, { useCallback, useMemo } from 'react';
import { Entity } from '../types';
import { getConfidenceColor, getEntityTypeColor } from '../utils/ambiguity';

interface NoteEditorProps {
  text: string;
  entities: Entity[];
  selectedEntityId: string | null;
  onTextChange: (text: string) => void;
  onEntityClick: (entity: Entity) => void;
  isAnalyzing: boolean;
}

interface TextSegment {
  type: 'text' | 'entity';
  content: string;
  entity?: Entity;
  start: number;
  end: number;
}

export function NoteEditor({
  text,
  entities,
  selectedEntityId,
  onTextChange,
  onEntityClick,
  isAnalyzing
}: NoteEditorProps) {
  // Split text into segments (plain text and entities)
  const segments = useMemo<TextSegment[]>(() => {
    if (entities.length === 0) {
      return [{ type: 'text', content: text, start: 0, end: text.length }];
    }

    const result: TextSegment[] = [];
    let lastEnd = 0;

    // Sort entities by start position
    const sortedEntities = [...entities].sort((a, b) => a.start - b.start);

    for (const entity of sortedEntities) {
      // Add plain text before entity
      if (entity.start > lastEnd) {
        result.push({
          type: 'text',
          content: text.slice(lastEnd, entity.start),
          start: lastEnd,
          end: entity.start
        });
      }

      // Add entity
      result.push({
        type: 'entity',
        content: text.slice(entity.start, entity.end),
        entity,
        start: entity.start,
        end: entity.end
      });

      lastEnd = entity.end;
    }

    // Add remaining text
    if (lastEnd < text.length) {
      result.push({
        type: 'text',
        content: text.slice(lastEnd),
        start: lastEnd,
        end: text.length
      });
    }

    return result;
  }, [text, entities]);

  const handleEntityClick = useCallback((entity: Entity, e: React.MouseEvent) => {
    e.stopPropagation();
    onEntityClick(entity);
  }, [onEntityClick]);

  return (
    <div className="relative">
      {/* Header */}
      <div className="flex items-center justify-between mb-3">
        <h2 className="text-lg font-semibold text-gray-800">Clinical Note</h2>
        <div className="flex items-center gap-4">
          {isAnalyzing && (
            <div className="flex items-center gap-2 text-sm text-blue-600">
              <svg className="animate-spin h-4 w-4" viewBox="0 0 24 24">
                <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" fill="none" />
                <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z" />
              </svg>
              Analyzing...
            </div>
          )}
          <div className="flex gap-2 text-xs">
            <span className="px-2 py-1 bg-blue-50 border border-blue-300 rounded">Finding</span>
            <span className="px-2 py-1 bg-purple-50 border border-purple-300 rounded">Procedure</span>
            <span className="px-2 py-1 bg-teal-50 border border-teal-300 rounded">Body Structure</span>
          </div>
        </div>
      </div>

      {/* Text input for editing */}
      <div className="mb-4">
        <textarea
          value={text}
          onChange={(e) => onTextChange(e.target.value)}
          placeholder="Enter or paste clinical note text here..."
          className="w-full h-32 p-4 border border-gray-300 rounded-lg resize-none focus:ring-2 focus:ring-blue-500 focus:border-transparent font-mono text-sm"
        />
      </div>

      {/* Annotated display */}
      <div className="border border-gray-200 rounded-lg bg-white p-4 min-h-[200px]">
        {text ? (
          <div className="text-gray-800 leading-relaxed whitespace-pre-wrap font-sans">
            {segments.map((segment, idx) => {
              if (segment.type === 'text') {
                return <span key={idx}>{segment.content}</span>;
              }

              const entity = segment.entity!;
              const isSelected = entity.id === selectedEntityId;
              const hasWarning = entity.ambiguity.isAmbiguous || entity.suggestions.length > 0;

              const baseColor = getEntityTypeColor(entity.entityType);
              const confidenceColor = getConfidenceColor(entity.ambiguity.confidence);

              return (
                <span
                  key={idx}
                  onClick={(e) => handleEntityClick(entity, e)}
                  className={`
                    relative inline-block cursor-pointer rounded px-1 py-0.5 mx-0.5
                    border-b-2 transition-all duration-150
                    ${baseColor}
                    ${isSelected ? 'ring-2 ring-blue-500 ring-offset-1' : 'hover:ring-1 hover:ring-blue-300'}
                    ${entity.ambiguity.confidence === 'low' ? 'border-b-red-400' : ''}
                    ${entity.ambiguity.confidence === 'medium' ? 'border-b-yellow-400' : ''}
                    ${entity.ambiguity.confidence === 'high' ? 'border-b-green-400' : ''}
                  `}
                  title={`${entity.linking.topTerm} (${(entity.linking.topScore * 100).toFixed(0)}%)`}
                >
                  {segment.content}
                  {hasWarning && (
                    <span className="absolute -top-1 -right-1 text-xs">
                      <span className="inline-block w-3 h-3 bg-amber-400 rounded-full text-white text-[8px] font-bold leading-3 text-center">
                        !
                      </span>
                    </span>
                  )}
                </span>
              );
            })}
          </div>
        ) : (
          <div className="text-gray-400 italic">
            Enter clinical note text above to see entity annotations...
          </div>
        )}
      </div>

      {/* Stats bar */}
      {entities.length > 0 && (
        <div className="mt-3 flex gap-4 text-sm text-gray-600">
          <span>
            <span className="font-medium">{entities.length}</span> entities detected
          </span>
          <span>
            <span className="font-medium text-amber-600">
              {entities.filter(e => e.ambiguity.isAmbiguous).length}
            </span> ambiguous
          </span>
          <span>
            <span className="font-medium text-red-600">
              {entities.filter(e => e.ambiguity.confidence === 'low').length}
            </span> low confidence
          </span>
        </div>
      )}
    </div>
  );
}
