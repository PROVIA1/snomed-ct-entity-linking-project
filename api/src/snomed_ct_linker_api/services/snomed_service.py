"""
SNOMED-CT graph service - provides concept lookups and hierarchy navigation.
"""

from dataclasses import dataclass


@dataclass
class SnomedConcept:
    """A SNOMED-CT concept with full details."""

    concept_id: str
    fully_specified_name: str | None = None
    preferred_term: str | None = None
    semantic_tag: str | None = None
    synonyms: list[str] | None = None
    parent_ids: list[str] | None = None
    child_ids: list[str] | None = None


class SnomedService:
    """
    Service for SNOMED-CT concept lookups and hierarchy navigation.

    Wraps the SNOMED graph (loaded from .gml file) and provides
    methods for concept lookup, hierarchy traversal, etc.
    """

    def __init__(self):
        """Initialize the service (graph loaded via load())."""
        self._graph = None

    @classmethod
    def load(cls, graph_path: str) -> "SnomedService":
        """
        Load the SNOMED graph from a serialized .gml file.

        Args:
            graph_path: Path to the .gml graph file

        Returns:
            Initialized SnomedService
        """
        # TODO: Implement graph loading
        # This should use:
        # research/scripts/load_snomed_graph.py -> load_snomed_from_serialized()

        service = cls()
        # from snomed_graph.snomed_graph import SnomedGraph
        # service._graph = SnomedGraph.from_serialized(graph_path)
        return service

    def get_concept(self, concept_id: str) -> SnomedConcept | None:
        """
        Look up a concept by its SNOMED-CT ID.

        Args:
            concept_id: The SNOMED-CT concept ID

        Returns:
            SnomedConcept if found, None otherwise
        """
        # TODO: Implement concept lookup
        if self._graph is None:
            return None
        return None

    def get_parents(self, concept_id: str) -> list[str]:
        """Get parent concept IDs."""
        # TODO: Implement
        return []

    def get_children(self, concept_id: str) -> list[str]:
        """Get child concept IDs."""
        # TODO: Implement
        return []

    def get_ancestors(self, concept_id: str, max_depth: int | None = None) -> list[str]:
        """Get all ancestor concept IDs up to max_depth."""
        # TODO: Implement
        return []

    def get_descendants(self, concept_id: str, max_depth: int | None = None) -> list[str]:
        """Get all descendant concept IDs up to max_depth."""
        # TODO: Implement
        return []

    @property
    def is_loaded(self) -> bool:
        """Check if the graph is loaded."""
        return self._graph is not None
