"""
SNOMED graph loading utilities
"""

from snomed_graph.snomed_graph import SnomedGraph
from pathlib import Path


def load_snomed_from_rf2(rf2_dir):
    """
    Load SNOMED graph from RF2 release files.
    
    Args:
        rf2_dir: Path to RF2 folder (must be named with proper release name,
                 e.g. "SnomedCT_InternationalRF2_PRODUCTION_20251101T120000Z")
    
    Note: This is slow. Run once to create the graph, then save it with 
          save_snomed_graph() for faster loading with load_snomed_from_serialized().
    """
    return SnomedGraph.from_rf2(str(rf2_dir))


def load_snomed_from_serialized(graph_file):
    """
    Load SNOMED graph from previously saved .gml file.
    This is much faster than loading from RF2.
    
    Args:
        graph_file: Path to saved .gml graph file
    """
    return SnomedGraph.from_serialized(str(graph_file))


def save_snomed_graph(SG, output_file):
    """
    Save SNOMED graph to .gml file
    
    Args:
        SG: SnomedGraph object
        output_file: Path where to save the graph
    """
    SG.save(str(output_file))


if __name__ == "__main__":
    # Example 1: Load from RF2 and save
    rf2_path = "research/data/snomedgraph/SnomedCT_InternationalRF2_PRODUCTION_20251101T120000Z"
    SG = load_snomed_from_rf2(rf2_path)
    save_snomed_graph(SG, "research/data/snomedgraph/full_concept_graph.gml")
    
    # Example 2: Load from saved file (faster)
    # SG = load_snomed_from_serialized("research/data/snomedgraph/full_concept_graph.gml")