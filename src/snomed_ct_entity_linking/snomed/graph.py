"""
SNOMED-CT graph service for concept lookups and hierarchy navigation.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from snomed_graph.snomed_graph import SnomedGraph


@dataclass
class SnomedConcept:
    """A SNOMED-CT concept with full details."""

    concept_id: str
    fully_specified_name: str | None = None
    preferred_term: str | None = None
    semantic_tag: str | None = None
    synonyms: list[str] = field(default_factory=list)
    parent_ids: list[str] = field(default_factory=list)
    child_ids: list[str] = field(default_factory=list)


class SnomedService:
    """
    Service for SNOMED-CT concept lookups and hierarchy navigation.

    Wraps the SNOMED graph (loaded from .gml file or RF2 release) and provides
    methods for concept lookup, hierarchy traversal, etc.
    """

    def __init__(self, graph: "SnomedGraph | None" = None):
        """
        Initialize the service.

        Args:
            graph: Optional pre-loaded SnomedGraph instance
        """
        self._graph = graph

    @classmethod
    def from_serialized(cls, graph_path: str | Path) -> "SnomedService":
        """
        Load the SNOMED graph from a serialized .gml file.

        This is the fast loading method - use this for production.

        Args:
            graph_path: Path to the .gml graph file

        Returns:
            Initialized SnomedService
        """
        from snomed_graph.snomed_graph import SnomedGraph

        graph = SnomedGraph.from_serialized(str(graph_path))
        return cls(graph=graph)

    @classmethod
    def from_rf2(cls, rf2_dir: str | Path) -> "SnomedService":
        """
        Load the SNOMED graph from RF2 release files.

        This is slow - only use for initial graph creation.

        Args:
            rf2_dir: Path to RF2 folder (must be named with proper release name)

        Returns:
            Initialized SnomedService
        """
        from snomed_graph.snomed_graph import SnomedGraph

        graph = SnomedGraph.from_rf2(str(rf2_dir))
        return cls(graph=graph)

    def save(self, output_path: str | Path) -> None:
        """
        Save the SNOMED graph to a .gml file for fast loading later.

        Args:
            output_path: Path where to save the graph
        """
        if self._graph is None:
            raise RuntimeError("No graph loaded")
        self._graph.save(str(output_path))

    def get_concept(self, concept_id: str) -> SnomedConcept | None:
        """
        Look up a concept by its SNOMED-CT ID.

        Args:
            concept_id: The SNOMED-CT concept ID

        Returns:
            SnomedConcept if found, None otherwise
        """
        if self._graph is None:
            return None

        try:
            node = self._graph.get_node(concept_id)
            if node is None:
                return None

            return SnomedConcept(
                concept_id=concept_id,
                fully_specified_name=node.get("fsn"),
                preferred_term=node.get("preferred_term"),
                semantic_tag=node.get("semantic_tag"),
                synonyms=node.get("synonyms", []),
                parent_ids=self.get_parents(concept_id),
                child_ids=self.get_children(concept_id),
            )
        except Exception as e:
            logger.debug(f"Error getting concept {concept_id}: {e}")
            return None

    def get_parents(self, concept_id: str) -> list[str]:
        """
        Get parent concept IDs.

        Args:
            concept_id: The SNOMED-CT concept ID

        Returns:
            List of parent concept IDs
        """
        if self._graph is None:
            return []
        try:
            return list(self._graph.get_parents(concept_id))
        except Exception as e:
            logger.debug(f"Error getting parents for {concept_id}: {e}")
            return []

    def get_children(self, concept_id: str) -> list[str]:
        """
        Get child concept IDs.

        Args:
            concept_id: The SNOMED-CT concept ID

        Returns:
            List of child concept IDs
        """
        if self._graph is None:
            return []
        try:
            return list(self._graph.get_children(concept_id))
        except Exception as e:
            logger.debug(f"Error getting children for {concept_id}: {e}")
            return []

    def get_ancestors(self, concept_id: str, _max_depth: int | None = None) -> list[str]:
        """
        Get all ancestor concept IDs up to max_depth.

        Args:
            concept_id: The SNOMED-CT concept ID
            _max_depth: Maximum depth to traverse (None for unlimited) - not yet implemented

        Returns:
            List of ancestor concept IDs
        """
        if self._graph is None:
            return []
        try:
            ancestors = list(self._graph.get_ancestors(concept_id))
            # Note: _max_depth filtering would need to be implemented if needed
            return ancestors
        except Exception as e:
            logger.debug(f"Error getting ancestors for {concept_id}: {e}")
            return []

    def get_descendants(self, concept_id: str, _max_depth: int | None = None) -> list[str]:
        """
        Get all descendant concept IDs up to max_depth.

        Args:
            concept_id: The SNOMED-CT concept ID
            _max_depth: Maximum depth to traverse (None for unlimited) - not yet implemented

        Returns:
            List of descendant concept IDs
        """
        if self._graph is None:
            return []
        try:
            descendants = list(self._graph.get_descendants(concept_id))
            # Note: _max_depth filtering would need to be implemented if needed
            return descendants
        except Exception as e:
            logger.debug(f"Error getting descendants for {concept_id}: {e}")
            return []

    @property
    def is_loaded(self) -> bool:
        """Check if the graph is loaded."""
        return self._graph is not None
