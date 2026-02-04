import { useState, useCallback, useRef, useEffect } from 'react';
import type { Entity, Candidate } from '../types';
import { analyzeNote } from '../services/api';

interface UseAnalysisOptions {
  debounceMs?: number;
  autoAnalyze?: boolean;
}

interface UseAnalysisResult {
  text: string;
  setText: (text: string) => void;
  entities: Entity[];
  selectedEntity: Entity | null;
  setSelectedEntityId: (id: string | null) => void;
  isAnalyzing: boolean;
  analyze: () => Promise<void>;
  selectCandidate: (entity: Entity, candidate: Candidate) => void;
  confirmEntity: (entity: Entity) => void;
  skipEntity: (entity: Entity) => void;
  error: string | null;
}

export function useAnalysis(options: UseAnalysisOptions = {}): UseAnalysisResult {
  const { debounceMs = 1000, autoAnalyze = true } = options;

  const [text, setTextInternal] = useState('');
  const [entities, setEntities] = useState<Entity[]>([]);
  const [selectedEntityId, setSelectedEntityId] = useState<string | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [lastAnalyzedText, setLastAnalyzedText] = useState('');

  const debounceTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const analyze = useCallback(async () => {
    if (!text.trim()) {
      setEntities([]);
      return;
    }

    if (text === lastAnalyzedText) {
      return;
    }

    setIsAnalyzing(true);
    setError(null);

    try {
      const result = await analyzeNote({ text });
      setEntities(result.entities);
      setLastAnalyzedText(text);

      // Auto-select first ambiguous entity if any
      const firstAmbiguous = result.entities.find(e => e.ambiguity.isAmbiguous);
      if (firstAmbiguous) {
        setSelectedEntityId(firstAmbiguous.id);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Analysis failed');
      console.error('Analysis error:', err);
    } finally {
      setIsAnalyzing(false);
    }
  }, [text, lastAnalyzedText]);

  // Debounced auto-analysis
  const setText = useCallback((newText: string) => {
    setTextInternal(newText);

    if (!autoAnalyze) return;

    if (debounceTimerRef.current) {
      clearTimeout(debounceTimerRef.current);
    }

    debounceTimerRef.current = setTimeout(() => {
      // Trigger analysis
      analyzeNote({ text: newText })
        .then(result => {
          setEntities(result.entities);
          setLastAnalyzedText(newText);
          const firstAmbiguous = result.entities.find(e => e.ambiguity.isAmbiguous);
          if (firstAmbiguous) {
            setSelectedEntityId(firstAmbiguous.id);
          }
        })
        .catch(err => {
          setError(err instanceof Error ? err.message : 'Analysis failed');
        })
        .finally(() => {
          setIsAnalyzing(false);
        });
      setIsAnalyzing(true);
    }, debounceMs);
  }, [autoAnalyze, debounceMs]);

  // Cleanup timer on unmount
  useEffect(() => {
    return () => {
      if (debounceTimerRef.current) {
        clearTimeout(debounceTimerRef.current);
      }
    };
  }, []);

  const selectedEntity = entities.find(e => e.id === selectedEntityId) || null;

  const selectCandidate = useCallback((entity: Entity, candidate: Candidate) => {
    setEntities(prev =>
      prev.map(e =>
        e.id === entity.id
          ? {
              ...e,
              userSelection: {
                conceptId: candidate.conceptId,
                confirmed: false
              }
            }
          : e
      )
    );
  }, []);

  const confirmEntity = useCallback((entity: Entity) => {
    setEntities(prev =>
      prev.map(e =>
        e.id === entity.id
          ? {
              ...e,
              userSelection: {
                conceptId: e.userSelection?.conceptId || e.linking.topConcept,
                confirmed: true
              }
            }
          : e
      )
    );

    // Move to next unconfirmed entity
    const currentIdx = entities.findIndex(e => e.id === entity.id);
    const nextUnconfirmed = entities.find(
      (e, idx) => idx > currentIdx && !e.userSelection?.confirmed
    );
    if (nextUnconfirmed) {
      setSelectedEntityId(nextUnconfirmed.id);
    } else {
      // Look from beginning
      const anyUnconfirmed = entities.find(e => !e.userSelection?.confirmed && e.id !== entity.id);
      setSelectedEntityId(anyUnconfirmed?.id || null);
    }
  }, [entities]);

  const skipEntity = useCallback((entity: Entity) => {
    // Move to next entity without confirming
    const currentIdx = entities.findIndex(e => e.id === entity.id);
    const nextEntity = entities[currentIdx + 1] || entities[0];
    if (nextEntity && nextEntity.id !== entity.id) {
      setSelectedEntityId(nextEntity.id);
    }
  }, [entities]);

  return {
    text,
    setText,
    entities,
    selectedEntity,
    setSelectedEntityId,
    isAnalyzing,
    analyze,
    selectCandidate,
    confirmEntity,
    skipEntity,
    error
  };
}
