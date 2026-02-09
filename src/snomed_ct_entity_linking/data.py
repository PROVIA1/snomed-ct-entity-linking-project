from pathlib import Path
import csv
import json
import re
import sys

# SNOMED RF2 files have very large text definition fields
csv.field_size_limit(sys.maxsize)


HIERARCHY_TO_TOPLEVEL = {
    "procedure": "procedure",
    "regime/therapy": "procedure",
    "body structure": "body structure",
    "morphologic abnormality": "body structure",
    "cell structure": "body structure",
    "finding": "finding",
    "disorder": "finding",
}

TOPLEVEL_TO_SHORT = {
    "procedure": "proc",
    "finding": "find",
    "body structure": "body",
}

PREFERRED_TERM_TYPE_ID = "900000000000003001"
HIERARCHY_PATTERN = re.compile(r'\(([^()]+)\)$')


def extract_hierarchy(concept_name: str) -> str | None:
    """Extract hierarchy from concept name, e.g. 'Diabetes (disorder)' -> 'disorder'."""
    match = HIERARCHY_PATTERN.search(concept_name)
    return match.group(1) if match else None


def create_concept_type_mappings(
    concept_file: str | Path,
    description_file: str | Path,
) -> dict[str, set[str]]:
    """
    Create concept ID sets grouped by top-level hierarchy from SNOMED CT RF2.

    Reads concepts and descriptions from RF2 files, filters to active preferred terms,
    and groups concept IDs by top-level hierarchy (procedure/finding/body structure).

    Args:
        concept_file: Path to sct2_Concept_*.txt file
        description_file: Path to sct2_Description_*.txt file

    Returns:
        Dict mapping hierarchy name to set of concept IDs:
        {"procedure": {"123", ...}, "finding": {...}, "body structure": {...}}
    """
    concept_file = Path(concept_file)
    description_file = Path(description_file)

    # Load active concept IDs
    active_concept_ids = set()
    with open(concept_file, 'r', encoding='utf-8') as file:
        reader = csv.DictReader(file, delimiter='\t')
        for row in reader:
            if row['active'] == '1':
                active_concept_ids.add(row['id'])

    # Load descriptions and filter to active preferred terms
    concept_id_to_hierarchy = {}
    with open(description_file, 'r', encoding='utf-8') as file:
        reader = csv.DictReader(file, delimiter='\t')
        for row in reader:
            concept_id = row['conceptId']
            is_active = row['active'] == '1'
            is_preferred_term = row['typeId'] == PREFERRED_TERM_TYPE_ID
            is_active_concept = concept_id in active_concept_ids

            if is_active and is_preferred_term and is_active_concept:
                hierarchy = extract_hierarchy(row['term'])
                if hierarchy:
                    concept_id_to_hierarchy[concept_id] = hierarchy.lower().strip()

    # Group concepts by top-level type
    type_to_concept_ids: dict[str, set[str]] = {
        "procedure": set(),
        "finding": set(),
        "body structure": set(),
    }

    for concept_id, hierarchy in concept_id_to_hierarchy.items():
        toplevel_type = HIERARCHY_TO_TOPLEVEL.get(hierarchy)
        if toplevel_type:
            type_to_concept_ids[toplevel_type].add(concept_id)

    return type_to_concept_ids


def load_sctid_syn(sctid_syn_path: str | Path) -> set[int]:
    """Load SNOMED CT concept IDs from JSON mapping file (e.g., proc_sctid_syn.json)."""
    with open(sctid_syn_path, 'r', encoding='utf-8') as file:
        concept_id_mapping = json.load(file)
        return set(int(concept_id) for concept_id in concept_id_mapping.keys())


def add_concept_class(
    annotations: list[dict],
    sctid_syn_directory: str | Path
) -> list[dict]:
    """
    Add concept class (proc/find/body) to annotations based on SNOMED CT hierarchy.

    Annotations with concept IDs not in the 3 main categories are filtered out.

    Args:
        annotations: List of annotation dicts with 'concept_id' key
        sctid_syn_directory: Directory containing the JSON mapping files

    Returns:
        Filtered list of annotations with 'cls' key added
    """
    sctid_syn_directory = Path(sctid_syn_directory)

    procedure_ids = load_sctid_syn(sctid_syn_directory / "proc_sctid_syn.json")
    procedure_ids.add(71388002)  # Special procedure code
    finding_ids = load_sctid_syn(sctid_syn_directory / "find_sctid_syn.json")
    body_ids = load_sctid_syn(sctid_syn_directory / "body_sctid_syn.json")

    classified_annotations = []
    for annotation in annotations:
        concept_id = int(annotation['concept_id'])

        if concept_id in procedure_ids:
            concept_class = "proc"
        elif concept_id in body_ids:
            concept_class = "body"
        elif concept_id in finding_ids:
            concept_class = "find"
        else:
            continue  # Skip unknown concept types

        classified_annotation = annotation.copy()
        classified_annotation['cls'] = concept_class
        classified_annotations.append(classified_annotation)

    return classified_annotations

