import { useEffect, useState, useRef } from 'react';
import { X, ChevronLeft, ZoomIn, ZoomOut, Maximize2, AlertCircle } from 'lucide-react';
import { getConceptHierarchy as fetchHierarchy, HierarchyResponse, ConceptInfo } from '../services/api';

// Internal node representation with semantic tag
interface ConceptNode {
  conceptId: string;
  term: string;
  fsn: string;
  semanticTag: string;
}

// Internal hierarchy representation
interface ConceptHierarchy {
  concept: ConceptNode;
  parents: ConceptNode[];
  children: ConceptNode[];
  attributes: Array<{
    type: string;
    target: ConceptNode;
  }>;
}

// Extract semantic tag from FSN like "Chest pain (finding)" -> "finding"
function extractSemanticTag(fsn: string): string {
  const match = fsn.match(/\(([^)]+)\)\s*$/);
  return match ? match[1] : 'unknown';
}

// Convert API ConceptInfo to internal ConceptNode
function toConceptNode(info: ConceptInfo): ConceptNode {
  return {
    conceptId: info.concept_id,
    term: info.term,
    fsn: info.fsn,
    semanticTag: extractSemanticTag(info.fsn),
  };
}

// Convert API response to internal hierarchy format
function toConceptHierarchy(response: HierarchyResponse): ConceptHierarchy {
  return {
    concept: toConceptNode(response.concept),
    parents: response.parents.map(toConceptNode),
    children: response.children.map(toConceptNode),
    attributes: response.relationships.map(rel => ({
      type: rel.type,
      target: toConceptNode(rel.target),
    })),
  };
}

function getSemanticTagColor(semanticTag: string): { bg: string; border: string; text: string } {
  const tag = semanticTag.toLowerCase();

  if (tag.includes('finding') || tag.includes('disorder')) {
    return { bg: '#dbeafe', border: '#3b82f6', text: '#1e40af' };
  }
  if (tag.includes('body') || tag.includes('structure')) {
    return { bg: '#f3e8ff', border: '#a855f7', text: '#7c3aed' };
  }
  if (tag.includes('procedure')) {
    return { bg: '#dcfce7', border: '#22c55e', text: '#166534' };
  }
  if (tag.includes('morphologic')) {
    return { bg: '#fef3c7', border: '#f59e0b', text: '#b45309' };
  }
  if (tag.includes('qualifier') || tag.includes('physical')) {
    return { bg: '#fce7f3', border: '#ec4899', text: '#be185d' };
  }

  return { bg: '#f1f5f9', border: '#94a3b8', text: '#475569' };
}

interface ConceptGraphProps {
  conceptId: string | null;
  onClose: () => void;
  onNavigate: (conceptId: string) => void;
  onWidthChange?: (width: number) => void;
}

interface NodePosition {
  x: number;
  y: number;
  node: ConceptNode;
  level: 'parent' | 'current' | 'child' | 'attribute';
}

const NODE_WIDTH = 200;
const NODE_HEIGHT = 56;
const COLUMN_GAP = 240;
const PANEL_WIDTH = 700;
const MIN_PANEL_WIDTH = 500;
const MAX_PANEL_WIDTH = 1200;

function TreeNode({
  node,
  x,
  y,
  isSelected,
  onClick,
  onMouseEnter,
  onMouseLeave,
}: {
  node: ConceptNode;
  x: number;
  y: number;
  isSelected?: boolean;
  onClick: () => void;
  onMouseEnter?: (e: React.MouseEvent) => void;
  onMouseLeave?: () => void;
}) {
  const colors = getSemanticTagColor(node.semanticTag);

  return (
    <g
      transform={`translate(${x - NODE_WIDTH / 2}, ${y - NODE_HEIGHT / 2})`}
      onClick={onClick}
      onMouseEnter={onMouseEnter}
      onMouseLeave={onMouseLeave}
      style={{ cursor: 'pointer' }}
      className="tree-node"
    >
      {/* Shadow */}
      <rect
        x={3}
        y={3}
        width={NODE_WIDTH}
        height={NODE_HEIGHT}
        rx={10}
        fill="rgba(0,0,0,0.08)"
      />
      {/* Node background */}
      <rect
        x={0}
        y={0}
        width={NODE_WIDTH}
        height={NODE_HEIGHT}
        rx={10}
        fill={isSelected ? colors.border : 'white'}
        stroke={colors.border}
        strokeWidth={isSelected ? 3 : 2}
      />
      {/* Semantic tag badge */}
      <rect
        x={NODE_WIDTH - 58}
        y={6}
        width={52}
        height={18}
        rx={4}
        fill={colors.bg}
      />
      <text
        x={NODE_WIDTH - 32}
        y={18}
        textAnchor="middle"
        fontSize={9}
        fill={colors.text}
        fontWeight={500}
      >
        {node.semanticTag.length > 8 ? node.semanticTag.slice(0, 7) + '..' : node.semanticTag}
      </text>
      {/* Term */}
      <text
        x={10}
        y={30}
        fontSize={12}
        fontWeight={600}
        fill={isSelected ? 'white' : '#1e293b'}
      >
        {node.term.length > 20 ? node.term.slice(0, 18) + '...' : node.term}
      </text>
      {/* Concept ID */}
      <text
        x={10}
        y={48}
        fontSize={10}
        fill={isSelected ? 'rgba(255,255,255,0.8)' : '#64748b'}
      >
        SCTID: {node.conceptId}
      </text>
    </g>
  );
}

function ConnectionLine({
  x1,
  y1,
  x2,
  y2,
  type = 'hierarchy',
  horizontal = true,
}: {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  type?: 'hierarchy' | 'attribute';
  horizontal?: boolean;
}) {
  const isHierarchy = type === 'hierarchy';

  // Create a curved path - horizontal or vertical
  let path: string;
  if (horizontal) {
    const midX = (x1 + x2) / 2;
    path = `M ${x1} ${y1} C ${midX} ${y1}, ${midX} ${y2}, ${x2} ${y2}`;
  } else {
    const midY = (y1 + y2) / 2;
    path = `M ${x1} ${y1} C ${x1} ${midY}, ${x2} ${midY}, ${x2} ${y2}`;
  }

  return (
    <>
      <path
        d={path}
        fill="none"
        stroke={isHierarchy ? '#94a3b8' : '#c084fc'}
        strokeWidth={isHierarchy ? 2 : 1.5}
        strokeDasharray={isHierarchy ? undefined : '6,4'}
      />
      {/* Arrow at end */}
      <circle
        cx={x2}
        cy={y2}
        r={4}
        fill={isHierarchy ? '#94a3b8' : '#c084fc'}
      />
    </>
  );
}

function RelationshipLabel({
  x,
  y,
  label,
}: {
  x: number;
  y: number;
  label: string;
}) {
  const displayLabel = label.length > 12 ? label.slice(0, 10) + '..' : label;
  const width = Math.max(70, displayLabel.length * 6 + 16);

  return (
    <g transform={`translate(${x}, ${y})`}>
      <rect
        x={-width / 2}
        y={-10}
        width={width}
        height={20}
        rx={4}
        fill="#f3e8ff"
        stroke="#c084fc"
        strokeWidth={1}
      />
      <text
        x={0}
        y={5}
        textAnchor="middle"
        fontSize={10}
        fill="#7c3aed"
        fontWeight={500}
      >
        {displayLabel}
      </text>
    </g>
  );
}

function LevelLabel({ x, y, label, color = '#94a3b8' }: { x: number; y: number; label: string; color?: string }) {
  return (
    <text
      x={x}
      y={y}
      textAnchor="middle"
      fontSize={11}
      fill={color}
      fontWeight={600}
      letterSpacing={1}
    >
      {label}
    </text>
  );
}

interface TooltipState {
  visible: boolean;
  x: number;
  y: number;
  node: ConceptNode | null;
}

export function ConceptGraph({ conceptId, onClose, onNavigate, onWidthChange }: ConceptGraphProps) {
  const [hierarchy, setHierarchy] = useState<ConceptHierarchy | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [history, setHistory] = useState<string[]>([]);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [panelWidth, setPanelWidth] = useState(PANEL_WIDTH);
  const [isResizing, setIsResizing] = useState(false);
  const [tooltip, setTooltip] = useState<TooltipState>({ visible: false, x: 0, y: 0, node: null });
  const svgRef = useRef<SVGSVGElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);

  // Handle panel resize
  useEffect(() => {
    if (!isResizing) return;

    const handleMouseMove = (e: MouseEvent) => {
      const newWidth = Math.max(MIN_PANEL_WIDTH, Math.min(MAX_PANEL_WIDTH, window.innerWidth - e.clientX));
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

  // Notify parent of initial width
  useEffect(() => {
    if (conceptId) {
      onWidthChange?.(panelWidth);
    } else {
      onWidthChange?.(0);
    }
  }, [conceptId, onWidthChange, panelWidth]);

  useEffect(() => {
    if (!conceptId) {
      setHierarchy(null);
      setError(null);
      return;
    }

    let cancelled = false;

    const loadHierarchy = async () => {
      setLoading(true);
      setError(null);

      try {
        const response = await fetchHierarchy(conceptId);
        if (cancelled) return;

        if (response) {
          setHierarchy(toConceptHierarchy(response));
        } else {
          setError('Failed to load hierarchy. Make sure the API is running with the SNOMED graph loaded.');
          setHierarchy(null);
        }
      } catch (e) {
        if (cancelled) return;
        setError(e instanceof Error ? e.message : 'Unknown error');
        setHierarchy(null);
      } finally {
        if (!cancelled) {
          setLoading(false);
          setZoom(1);
          setPan({ x: 0, y: 0 });
        }
      }
    };

    loadHierarchy();

    return () => {
      cancelled = true;
    };
  }, [conceptId]);

  const handleNavigate = (newConceptId: string) => {
    if (conceptId) {
      setHistory(prev => [...prev, conceptId]);
    }
    onNavigate(newConceptId);
  };

  const handleBack = () => {
    if (history.length > 0) {
      const prev = history[history.length - 1];
      setHistory(h => h.slice(0, -1));
      onNavigate(prev);
    }
  };

  const handleZoomIn = () => setZoom(z => Math.min(z + 0.2, 2));
  const handleZoomOut = () => setZoom(z => Math.max(z - 0.2, 0.5));
  const handleResetView = () => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  };

  const handleTooltipEnter = (e: React.MouseEvent, node: ConceptNode) => {
    const containerRect = containerRef.current?.getBoundingClientRect();
    if (containerRect) {
      setTooltip({
        visible: true,
        x: e.clientX - containerRect.left,
        y: e.clientY - containerRect.top,
        node,
      });
    }
  };

  const handleTooltipLeave = () => {
    setTooltip({ visible: false, x: 0, y: 0, node: null });
  };

  if (!conceptId) return null;

  // Calculate node positions - HORIZONTAL LAYOUT (left to right: Parents -> Current -> Children)
  const positions: NodePosition[] = [];
  const connections: Array<{ from: NodePosition; to: NodePosition; type: 'hierarchy' | 'attribute'; label?: string }> = [];

  const hasChildren = (hierarchy?.children.length || 0) > 0;
  const hasParents = (hierarchy?.parents.length || 0) > 0;
  const hasAttributes = (hierarchy?.attributes.length || 0) > 0;

  // Calculate number of columns needed
  const numColumns = 1 + (hasParents ? 1 : 0) + (hasChildren ? 1 : 0);
  const svgWidth = Math.max(panelWidth - 40, numColumns * COLUMN_GAP + 100);

  // Calculate max vertical items in any column
  const maxItems = Math.max(
    hierarchy?.parents.length || 0,
    hierarchy?.children.length || 0,
    1
  );
  const rowSpacing = NODE_HEIGHT + 20;
  const svgHeight = Math.max(300, maxItems * rowSpacing + 120 + (hasAttributes ? 100 : 0));

  const centerY = (svgHeight - (hasAttributes ? 80 : 0)) / 2;

  if (hierarchy) {
    // Calculate column X positions - center concept in middle, parents left, children right
    let currentX = svgWidth / 2;

    // Adjust center position based on what columns we have
    if (hasParents && hasChildren) {
      currentX = svgWidth / 2;
    } else if (hasParents) {
      currentX = svgWidth / 2 + COLUMN_GAP / 2;
    } else if (hasChildren) {
      currentX = svgWidth / 2 - COLUMN_GAP / 2;
    }

    // Parents (left column)
    if (hierarchy.parents.length > 0) {
      const parentCount = hierarchy.parents.length;
      const parentHeight = parentCount * rowSpacing;
      const parentStartY = centerY - parentHeight / 2 + rowSpacing / 2;

      hierarchy.parents.forEach((parent, i) => {
        const y = parentStartY + i * rowSpacing;
        positions.push({ x: currentX - COLUMN_GAP, y, node: parent, level: 'parent' });
      });
    }

    // Current concept (center column)
    const currentPos: NodePosition = {
      x: currentX,
      y: centerY,
      node: hierarchy.concept,
      level: 'current',
    };
    positions.push(currentPos);

    // Connect parents to current
    positions
      .filter(p => p.level === 'parent')
      .forEach(parentPos => {
        connections.push({ from: parentPos, to: currentPos, type: 'hierarchy' });
      });

    // Children (right column)
    if (hierarchy.children.length > 0) {
      const childCount = hierarchy.children.length;
      const childHeight = childCount * rowSpacing;
      const childStartY = centerY - childHeight / 2 + rowSpacing / 2;

      hierarchy.children.forEach((child, i) => {
        const y = childStartY + i * rowSpacing;
        const childPos: NodePosition = { x: currentX + COLUMN_GAP, y, node: child, level: 'child' };
        positions.push(childPos);
        connections.push({ from: currentPos, to: childPos, type: 'hierarchy' });
      });
    }

    // Attributes (below current concept)
    if (hierarchy.attributes.length > 0) {
      const attrStartX = currentX - ((hierarchy.attributes.length - 1) * (NODE_WIDTH + 20)) / 2;
      const attrY = svgHeight - NODE_HEIGHT - 20;

      hierarchy.attributes.forEach((attr, i) => {
        const attrPos: NodePosition = {
          x: attrStartX + i * (NODE_WIDTH + 20),
          y: attrY,
          node: attr.target,
          level: 'attribute',
        };
        positions.push(attrPos);
        connections.push({
          from: currentPos,
          to: attrPos,
          type: 'attribute',
          label: attr.type,
        });
      });
    }
  }

  // Calculate column label X positions
  const currentNodePos = positions.find(p => p.level === 'current');
  const parentLabelX = hasParents && currentNodePos ? currentNodePos.x - COLUMN_GAP : 0;
  const currentLabelX = currentNodePos?.x || svgWidth / 2;
  const childLabelX = hasChildren && currentNodePos ? currentNodePos.x + COLUMN_GAP : 0;

  return (
    <div
      className="fixed inset-y-0 right-0 bg-slate-50 shadow-2xl border-l border-slate-200 z-50 flex flex-col animate-in"
      style={{ width: panelWidth }}
    >
      {/* Resize handle */}
      <div
        className="absolute left-0 top-0 bottom-0 w-2 cursor-ew-resize hover:bg-blue-500/20 active:bg-blue-500/30 transition-colors z-10"
        onMouseDown={() => setIsResizing(true)}
        title="Drag to resize"
      />
      {/* Header */}
      <div className="flex items-center justify-between px-4 py-3 border-b border-slate-200 bg-white">
        <div className="flex items-center gap-2">
          {history.length > 0 && (
            <button
              onClick={handleBack}
              className="p-1.5 hover:bg-slate-100 rounded-lg transition-colors text-slate-600"
              title="Go back"
            >
              <ChevronLeft className="w-4 h-4" />
            </button>
          )}
          <h2 className="font-semibold text-slate-800">SNOMED CT Hierarchy</h2>
          {hierarchy && (
            <span className="text-sm text-slate-500">— {hierarchy.concept.term}</span>
          )}
        </div>
        <div className="flex items-center gap-1">
          <button
            onClick={handleZoomOut}
            className="p-1.5 hover:bg-slate-100 rounded-lg transition-colors text-slate-500"
            title="Zoom out"
          >
            <ZoomOut className="w-4 h-4" />
          </button>
          <span className="text-xs text-slate-500 w-12 text-center">{Math.round(zoom * 100)}%</span>
          <button
            onClick={handleZoomIn}
            className="p-1.5 hover:bg-slate-100 rounded-lg transition-colors text-slate-500"
            title="Zoom in"
          >
            <ZoomIn className="w-4 h-4" />
          </button>
          <button
            onClick={handleResetView}
            className="p-1.5 hover:bg-slate-100 rounded-lg transition-colors text-slate-500"
            title="Reset view"
          >
            <Maximize2 className="w-4 h-4" />
          </button>
          <div className="w-px h-5 bg-slate-200 mx-2" />
          <button
            onClick={onClose}
            className="p-1.5 hover:bg-slate-100 rounded-lg transition-colors"
          >
            <X className="w-5 h-5 text-slate-500" />
          </button>
        </div>
      </div>

      {/* Graph Container */}
      <div
        ref={containerRef}
        className="flex-1 overflow-auto bg-gradient-to-b from-slate-50 to-slate-100 relative"
      >
        {loading ? (
          <div className="flex items-center justify-center h-full">
            <div className="w-8 h-8 border-2 border-blue-500 border-t-transparent rounded-full animate-spin" />
          </div>
        ) : error ? (
          <div className="flex items-center justify-center h-full p-6">
            <div className="text-center max-w-sm">
              <AlertCircle className="w-10 h-10 text-rose-400 mx-auto mb-3" />
              <p className="text-sm text-slate-600 mb-2">Failed to load hierarchy</p>
              <p className="text-xs text-slate-500">{error}</p>
              <p className="text-xs text-slate-400 mt-4">
                Make sure the API is running and has loaded the SNOMED graph.
              </p>
            </div>
          </div>
        ) : hierarchy ? (
          <>
          <svg
            ref={svgRef}
            width={svgWidth}
            height={svgHeight}
            viewBox={`${-pan.x} ${-pan.y} ${svgWidth / zoom} ${svgHeight / zoom}`}
            className="select-none mx-auto"
            style={{ display: 'block' }}
          >
            {/* Grid pattern */}
            <defs>
              <pattern id="grid" width="24" height="24" patternUnits="userSpaceOnUse">
                <path d="M 24 0 L 0 0 0 24" fill="none" stroke="#e2e8f0" strokeWidth="0.5" />
              </pattern>
            </defs>
            <rect x={-pan.x} y={-pan.y} width="100%" height="100%" fill="url(#grid)" />

            {/* Column labels - at top of each column */}
            {hasParents && (
              <LevelLabel x={parentLabelX} y={30} label="PARENTS" />
            )}
            <LevelLabel x={currentLabelX} y={30} label="SELECTED" color="#3b82f6" />
            {hasChildren && (
              <LevelLabel x={childLabelX} y={30} label="CHILDREN" />
            )}

            {/* Connection lines */}
            {connections.map((conn, i) => {
              const isHorizontal = conn.type === 'hierarchy';
              const fromX = conn.from.x + (isHorizontal ? NODE_WIDTH / 2 : 0);
              const fromY = conn.from.y + (isHorizontal ? 0 : NODE_HEIGHT / 2);
              const toX = conn.to.x + (isHorizontal ? -NODE_WIDTH / 2 : 0);
              const toY = conn.to.y + (isHorizontal ? 0 : -NODE_HEIGHT / 2);

              return (
                <g key={i}>
                  <ConnectionLine
                    x1={fromX}
                    y1={fromY}
                    x2={toX}
                    y2={toY}
                    type={conn.type}
                    horizontal={isHorizontal}
                  />
                  {conn.label && (
                    <RelationshipLabel
                      x={(conn.from.x + conn.to.x) / 2}
                      y={(conn.from.y + conn.to.y) / 2}
                      label={conn.label}
                    />
                  )}
                </g>
              );
            })}

            {/* "is-a" labels on hierarchy connections */}
            {connections.filter(c => c.type === 'hierarchy').map((conn, i) => {
              const midX = (conn.from.x + conn.to.x) / 2;
              const midY = (conn.from.y + conn.to.y) / 2 - 8;
              return (
                <text
                  key={`label-${i}`}
                  x={midX}
                  y={midY}
                  textAnchor="middle"
                  fontSize={10}
                  fill="#94a3b8"
                  fontStyle="italic"
                >
                  is-a
                </text>
              );
            })}

            {/* Nodes */}
            {positions.map((pos, i) => (
              <TreeNode
                key={pos.node.conceptId + i}
                node={pos.node}
                x={pos.x}
                y={pos.y}
                isSelected={pos.level === 'current'}
                onClick={() => handleNavigate(pos.node.conceptId)}
                onMouseEnter={(e) => handleTooltipEnter(e, pos.node)}
                onMouseLeave={handleTooltipLeave}
              />
            ))}
          </svg>
          {/* Tooltip */}
          {tooltip.visible && tooltip.node && (
            <div
              className="absolute z-50 pointer-events-none bg-slate-900 text-white px-3 py-2 rounded-lg shadow-xl text-sm max-w-xs"
              style={{
                left: tooltip.x + 12,
                top: tooltip.y + 12,
              }}
            >
              <div className="font-semibold mb-1">{tooltip.node.term}</div>
              <div className="text-slate-300 text-xs mb-1">{tooltip.node.fsn}</div>
              <div className="flex items-center gap-2 text-xs">
                <span className="px-1.5 py-0.5 bg-slate-700 rounded">{tooltip.node.semanticTag}</span>
                <span className="text-slate-400">SCTID: {tooltip.node.conceptId}</span>
              </div>
            </div>
          )}
          </>
        ) : null}
      </div>

      {/* Legend */}
      <div className="px-4 py-3 border-t border-slate-200 bg-white">
        <div className="flex items-center gap-6 text-xs text-slate-500">
          <div className="flex items-center gap-2">
            <svg width="24" height="12">
              <line x1="0" y1="6" x2="20" y2="6" stroke="#94a3b8" strokeWidth="2" />
              <circle cx="20" cy="6" r="3" fill="#94a3b8" />
            </svg>
            <span>is-a (hierarchy)</span>
          </div>
          <div className="flex items-center gap-2">
            <svg width="24" height="12">
              <line x1="0" y1="6" x2="20" y2="6" stroke="#c084fc" strokeWidth="1.5" strokeDasharray="4,3" />
              <circle cx="20" cy="6" r="3" fill="#c084fc" />
            </svg>
            <span>relationship</span>
          </div>
          <div className="ml-auto text-slate-400">
            Click any node to navigate
          </div>
        </div>
      </div>
    </div>
  );
}
