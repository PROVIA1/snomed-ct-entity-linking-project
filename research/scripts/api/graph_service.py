"""
SNOMED CT Graph service for hierarchy lookups.

Loads the SNOMED graph once at startup and provides hierarchy queries.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

# Path to the pre-built graph file
GRAPH_FILE = Path(__file__).parent.parent.parent / "data" / "snomedgraph" / "full_concept_graph.gml"


class GraphNotInitializedError(Exception):
    """Raised when graph methods are called before initialization."""
    pass


class ConceptNotFoundError(Exception):
    """Raised when a concept ID is not found in the graph."""
    pass


class GraphService:
    """
    Singleton service for SNOMED CT hierarchy lookups.

    Loads the graph once at startup (~60s) and provides fast queries.
    """

    def __init__(self):
        self.graph = None
        self._initialized = False

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    def initialize(self, graph_file: Path = None) -> None:
        """
        Load the SNOMED graph from file.

        Args:
            graph_file: Path to the .gml graph file.
                       Defaults to the standard location.
        """
        from snomed_graph.snomed_graph import SnomedGraph

        graph_path = graph_file or GRAPH_FILE

        if not graph_path.exists():
            print(f"WARNING: SNOMED graph file not found at {graph_path}")
            print("Hierarchy endpoints will return 503.")
            return

        print(f"Loading SNOMED graph from {graph_path}...")
        print("(This takes ~60 seconds on first load)")

        self.graph = SnomedGraph.from_serialized(str(graph_path))
        self._initialized = True

        print(f"SNOMED graph loaded: {len(self.graph.G.nodes)} concepts")

    def _to_int(self, concept_id: str) -> int:
        """Convert concept ID to integer (graph uses int keys)."""
        try:
            return int(concept_id)
        except ValueError:
            raise ConceptNotFoundError(f"Invalid concept ID: {concept_id}")

    def _concept_to_dict(self, concept_id: int) -> Dict:
        """Convert a concept to a dictionary."""
        try:
            details = self.graph.get_concept_details(concept_id)
            return {
                "concept_id": str(concept_id),
                "fsn": details.fsn,
                "term": details.fsn.split(" (")[0] if " (" in details.fsn else details.fsn,
            }
        except KeyError:
            return {
                "concept_id": str(concept_id),
                "fsn": f"Unknown concept ({concept_id})",
                "term": "Unknown concept",
            }

    def get_concept(self, concept_id: str) -> Dict:
        """
        Get concept details.

        Args:
            concept_id: SNOMED CT concept ID

        Returns:
            Dictionary with concept details
        """
        if not self._initialized:
            raise GraphNotInitializedError("Graph not initialized")

        cid = self._to_int(concept_id)

        if cid not in self.graph.G.nodes:
            raise ConceptNotFoundError(f"Concept {concept_id} not found in graph")

        return self._concept_to_dict(cid)

    def get_hierarchy(self, concept_id: str, include_relationships: bool = True) -> Dict:
        """
        Get full hierarchy for a concept.

        Args:
            concept_id: SNOMED CT concept ID
            include_relationships: Whether to include non-is-a relationships

        Returns:
            Dictionary with concept, parents, children, and relationships
        """
        if not self._initialized:
            raise GraphNotInitializedError("Graph not initialized")

        cid = self._to_int(concept_id)

        if cid not in self.graph.G.nodes:
            raise ConceptNotFoundError(f"Concept {concept_id} not found in graph")

        # Get concept details
        concept = self._concept_to_dict(cid)

        # Get parents (is-a going up)
        parents = []
        try:
            parent_concepts = self.graph.get_parents(cid)
            for p in parent_concepts:
                # parent_concepts returns SnomedConceptDetails objects
                parents.append({
                    "concept_id": str(p.sctid),
                    "fsn": p.fsn,
                    "term": p.fsn.split(" (")[0] if " (" in p.fsn else p.fsn,
                })
        except Exception:
            pass

        # Get children (is-a going down)
        children = []
        try:
            child_concepts = self.graph.get_children(cid)
            for c in child_concepts[:20]:  # Limit to 20 children
                children.append({
                    "concept_id": str(c.sctid),
                    "fsn": c.fsn,
                    "term": c.fsn.split(" (")[0] if " (" in c.fsn else c.fsn,
                })
        except Exception:
            pass

        # Get relationships (non-is-a)
        relationships = []
        if include_relationships:
            try:
                rels = self.graph.get_inferred_relationships(cid)
                for rel_group in rels:
                    # rel_group contains relationship info
                    for rel in rel_group.relationships:
                        relationships.append({
                            "type": rel.type_concept.fsn.split(" (")[0] if " (" in rel.type_concept.fsn else rel.type_concept.fsn,
                            "type_id": str(rel.type_concept.sctid),
                            "target": {
                                "concept_id": str(rel.target_concept.sctid),
                                "fsn": rel.target_concept.fsn,
                                "term": rel.target_concept.fsn.split(" (")[0] if " (" in rel.target_concept.fsn else rel.target_concept.fsn,
                            }
                        })
            except Exception:
                pass

        return {
            "concept": concept,
            "parents": parents,
            "children": children,
            "children_truncated": len(child_concepts) > 20 if 'child_concepts' in dir() else False,
            "relationships": relationships,
        }

    def get_path_to_root(self, concept_id: str) -> List[Dict]:
        """
        Get path from concept to root.

        Args:
            concept_id: SNOMED CT concept ID

        Returns:
            List of concepts from this concept to root
        """
        if not self._initialized:
            raise GraphNotInitializedError("Graph not initialized")

        cid = self._to_int(concept_id)

        if cid not in self.graph.G.nodes:
            raise ConceptNotFoundError(f"Concept {concept_id} not found in graph")

        path = []
        try:
            path_rels = self.graph.path_to_root(cid)
            # path_to_root returns list of relationships
            seen = set()
            for rel in path_rels:
                source_id = rel.source_concept.sctid
                if source_id not in seen:
                    seen.add(source_id)
                    path.append({
                        "concept_id": str(source_id),
                        "fsn": rel.source_concept.fsn,
                        "term": rel.source_concept.fsn.split(" (")[0] if " (" in rel.source_concept.fsn else rel.source_concept.fsn,
                    })
                target_id = rel.target_concept.sctid
                if target_id not in seen:
                    seen.add(target_id)
                    path.append({
                        "concept_id": str(target_id),
                        "fsn": rel.target_concept.fsn,
                        "term": rel.target_concept.fsn.split(" (")[0] if " (" in rel.target_concept.fsn else rel.target_concept.fsn,
                    })
        except Exception:
            pass

        return path

    def check_health(self) -> Dict:
        """Check health of the graph service."""
        return {
            "initialized": self._initialized,
            "concept_count": len(self.graph.G.nodes) if self.graph else 0,
            "edge_count": len(self.graph.G.edges) if self.graph else 0,
        }


# Global singleton instance
graph_service = GraphService()
