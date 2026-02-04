import { useState } from 'react';
import type { Entity, Candidate } from '../types';
import { getConfidenceColor } from '../utils/ambiguity';
import { LLMExplanationPanel } from './LLMExplanation';

interface EntityDetailsPanelProps {
  entity: Entity | null;
  noteText: string;
  onSelectCandidate: (entity: Entity, candidate: Candidate) => void;
  onConfirm: (entity: Entity) => void;
  onSkip: (entity: Entity) => void;
}

export function EntityDetailsPanel({
  entity,
  noteText,
  onSelectCandidate,
  onConfirm,
  onSkip
}: EntityDetailsPanelProps) {
  const [expandedCandidates, setExpandedCandidates] = useState(false);

  if (!entity) {
    return (
      <div className="bg-gray-50 rounded-lg p-6 h-full flex items-center justify-center">
        <div className="text-center text-gray-500">
          <svg className="w-12 h-12 mx-auto mb-3 text-gray-300" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M15 15l-2 5L9 9l11 4-5 2zm0 0l5 5M7.188 2.239l.777 2.897M5.136 7.965l-2.898-.777M13.95 4.05l-2.122 2.122m-5.657 5.656l-2.12 2.122" />
          </svg>
          <p className="font-medium">Select an entity</p>
          <p className="text-sm mt-1">Click on a highlighted term in the note to see details</p>
        </div>
      </div>
    );
  }

  const { linking, ambiguity, entityType } = entity;
  const topCandidates = expandedCandidates
    ? linking.candidates
    : linking.candidates.slice(0, 5);

  const confidenceColorClass = getConfidenceColor(ambiguity.confidence);

  return (
    <div className="bg-white rounded-lg border border-gray-200 h-full flex flex-col">
      {/* Header */}
      <div className="p-4 border-b border-gray-200">
        <div className="flex items-start justify-between">
          <div>
            <h3 className="text-lg font-semibold text-gray-900">
              "{entity.mention}"
            </h3>
            <p className="text-sm text-gray-500 mt-1">
              Characters {entity.start}-{entity.end}
              {entity.section && <span> in {entity.section}</span>}
            </p>
          </div>
          <span className={`
            px-2 py-1 text-xs font-medium rounded capitalize
            ${entityType === 'finding' ? 'bg-blue-100 text-blue-800' : ''}
            ${entityType === 'procedure' ? 'bg-purple-100 text-purple-800' : ''}
            ${entityType === 'body structure' ? 'bg-teal-100 text-teal-800' : ''}
          `}>
            {entityType}
          </span>
        </div>

        {/* Confidence indicator */}
        <div className="mt-3 flex items-center gap-2">
          <span className={`
            inline-flex items-center px-2 py-1 rounded text-xs font-medium
            ${confidenceColorClass}
          `}>
            {ambiguity.confidence === 'high' && '✓ High Confidence'}
            {ambiguity.confidence === 'medium' && '~ Medium Confidence'}
            {ambiguity.confidence === 'low' && '! Low Confidence'}
          </span>
          {ambiguity.isAmbiguous && (
            <span className="inline-flex items-center px-2 py-1 rounded text-xs font-medium bg-amber-100 text-amber-800">
              ⚠ Ambiguous
            </span>
          )}
        </div>

        {/* Scores */}
        <div className="mt-3 grid grid-cols-2 gap-2 text-sm">
          <div>
            <span className="text-gray-500">Detection:</span>
            <span className="ml-2 font-medium">{(entity.detectionScore * 100).toFixed(0)}%</span>
          </div>
          <div>
            <span className="text-gray-500">Linking:</span>
            <span className="ml-2 font-medium">{(linking.topScore * 100).toFixed(0)}%</span>
          </div>
        </div>
      </div>

      {/* Candidates list */}
      <div className="flex-1 overflow-auto p-4">
        <h4 className="text-sm font-medium text-gray-700 mb-3">
          Candidate Concepts ({linking.candidates.length})
        </h4>

        <div className="space-y-2">
          {topCandidates.map((candidate, idx) => {
            const isSelected = entity.userSelection?.conceptId === candidate.conceptId;
            const isTop = idx === 0 && !entity.userSelection;
            const scoreGapFromTop = linking.candidates[0].score - candidate.score;
            const isCloseToTop = scoreGapFromTop < 0.05 && idx > 0;

            return (
              <button
                key={candidate.conceptId}
                onClick={() => onSelectCandidate(entity, candidate)}
                className={`
                  w-full text-left p-3 rounded-lg border transition-all
                  ${isSelected ? 'border-blue-500 bg-blue-50 ring-1 ring-blue-500' : ''}
                  ${isTop && !isSelected ? 'border-green-300 bg-green-50' : ''}
                  ${!isSelected && !isTop ? 'border-gray-200 hover:border-gray-300 hover:bg-gray-50' : ''}
                `}
              >
                <div className="flex items-start justify-between">
                  <div className="flex-1 min-w-0">
                    <div className="flex items-center gap-2">
                      <span className="font-medium text-gray-900 truncate">
                        {candidate.term}
                      </span>
                      {isTop && !entity.userSelection && (
                        <span className="text-xs px-1.5 py-0.5 bg-green-100 text-green-700 rounded">
                          Top
                        </span>
                      )}
                      {isCloseToTop && (
                        <span className="text-xs px-1.5 py-0.5 bg-amber-100 text-amber-700 rounded">
                          Close
                        </span>
                      )}
                      {isSelected && (
                        <span className="text-xs px-1.5 py-0.5 bg-blue-100 text-blue-700 rounded">
                          Selected
                        </span>
                      )}
                    </div>
                    <div className="text-xs text-gray-500 mt-1 flex items-center gap-2">
                      <span className="font-mono">{candidate.conceptId}</span>
                      {candidate.semanticTag && (
                        <span className="px-1.5 py-0.5 bg-gray-100 rounded">
                          {candidate.semanticTag}
                        </span>
                      )}
                    </div>
                  </div>
                  <div className="text-right ml-2">
                    <div className={`
                      text-sm font-medium
                      ${candidate.score >= 0.85 ? 'text-green-600' : ''}
                      ${candidate.score >= 0.7 && candidate.score < 0.85 ? 'text-yellow-600' : ''}
                      ${candidate.score < 0.7 ? 'text-red-600' : ''}
                    `}>
                      {(candidate.score * 100).toFixed(1)}%
                    </div>
                  </div>
                </div>
              </button>
            );
          })}
        </div>

        {linking.candidates.length > 5 && (
          <button
            onClick={() => setExpandedCandidates(!expandedCandidates)}
            className="mt-2 text-sm text-blue-600 hover:text-blue-800"
          >
            {expandedCandidates
              ? 'Show fewer'
              : `Show ${linking.candidates.length - 5} more...`}
          </button>
        )}

        {/* LLM Explanation */}
        <div className="mt-4">
          <LLMExplanationPanel entity={entity} noteText={noteText} />
        </div>
      </div>

      {/* Actions */}
      <div className="p-4 border-t border-gray-200 flex gap-2">
        <button
          onClick={() => onConfirm(entity)}
          className="flex-1 px-4 py-2 bg-green-600 text-white rounded-lg hover:bg-green-700 transition-colors font-medium"
        >
          Confirm
        </button>
        <button
          onClick={() => onSkip(entity)}
          className="px-4 py-2 border border-gray-300 text-gray-700 rounded-lg hover:bg-gray-50 transition-colors"
        >
          Skip
        </button>
      </div>
    </div>
  );
}
