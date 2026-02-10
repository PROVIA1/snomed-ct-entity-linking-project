import csv
import json
import re
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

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
FSN_TYPE_ID = "900000000000003001"  # Fully Specified Name
SYNONYM_TYPE_ID = "900000000000013009"  # Synonym

HIERARCHY_PATTERN = re.compile(r"\(([^()]+)\)$")

# Semantic tags to include for term extraction (clinical concepts)
DEFAULT_SEMANTIC_TAGS = {
    "procedure",
    "body structure",
    "finding",
    "disorder",
    "morphologic abnormality",
    "regime/therapy",
    "cell structure",
}

# SNOMED CT hierarchy root concept IDs
BODY_STRUCTURE_ROOT = 123037004
PROCEDURE_ROOT = 71388002
CLINICAL_FINDING_ROOT = 404684003
ISA_RELATIONSHIP_TYPE = 116680003


def extract_hierarchy(concept_name: str) -> str | None:
    """Extract hierarchy from concept name, e.g. 'Diabetes (disorder)' -> 'disorder'."""
    match = HIERARCHY_PATTERN.search(concept_name)
    return match.group(1) if match else None


def strip_semantic_tag(term: str) -> str:
    """Strip semantic tag from FSN, e.g. 'Diabetes (disorder)' -> 'Diabetes'."""
    return re.sub(r"\s*\([^)]+\)$", "", term).strip()


def has_parentheses(term: str) -> bool:
    """Check if term contains parentheses (used to filter noisy synonyms)."""
    return "(" in term or ")" in term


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
    with open(concept_file, encoding="utf-8") as file:
        reader = csv.DictReader(file, delimiter="\t")
        for row in reader:
            if row["active"] == "1":
                active_concept_ids.add(row["id"])

    # Load descriptions and filter to active preferred terms
    concept_id_to_hierarchy = {}
    with open(description_file, encoding="utf-8") as file:
        reader = csv.DictReader(file, delimiter="\t")
        for row in reader:
            concept_id = row["conceptId"]
            is_active = row["active"] == "1"
            is_preferred_term = row["typeId"] == PREFERRED_TERM_TYPE_ID
            is_active_concept = concept_id in active_concept_ids

            if is_active and is_preferred_term and is_active_concept:
                hierarchy = extract_hierarchy(row["term"])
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
    with open(sctid_syn_path, encoding="utf-8") as file:
        concept_id_mapping = json.load(file)
        return {int(concept_id) for concept_id in concept_id_mapping}


def add_concept_class(annotations: list[dict], sctid_syn_directory: str | Path) -> list[dict]:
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
        concept_id = int(annotation["concept_id"])

        if concept_id in procedure_ids:
            concept_class = "proc"
        elif concept_id in body_ids:
            concept_class = "body"
        elif concept_id in finding_ids:
            concept_class = "find"
        else:
            continue  # Skip unknown concept types

        classified_annotation = annotation.copy()
        classified_annotation["cls"] = concept_class
        classified_annotations.append(classified_annotation)

    return classified_annotations


def extract_snomed_terms(
    concept_file: str | Path,
    description_file: str | Path,
    semantic_tags: set[str] | None = None,
    language: str = "en",
) -> list[dict]:
    """
    Extract SNOMED CT terms from RF2 files for indexing.

    Filters to active concepts in specified semantic types, cleans terms
    (strips FSN semantic tags, removes noisy synonyms with parentheses).

    Args:
        concept_file: Path to sct2_Concept_*.txt file
        description_file: Path to sct2_Description_*.txt file
        semantic_tags: Set of semantic tags to include (default: clinical concepts)
        language: Language code to filter by (default: "en")

    Returns:
        List of dicts with keys: concept_id, term, desc_type_id, semantic_tag
    """
    concept_file = Path(concept_file)
    description_file = Path(description_file)
    semantic_tags = semantic_tags or DEFAULT_SEMANTIC_TAGS

    # Load active concept IDs
    active_concept_ids = set()
    with open(concept_file, encoding="utf-8") as file:
        reader = csv.DictReader(file, delimiter="\t")
        for row in reader:
            if row["active"] == "1":
                active_concept_ids.add(row["id"])

    # First pass: build concept_id -> semantic_tag lookup from FSN terms
    concept_to_semantic_tag: dict[str, str] = {}
    with open(description_file, encoding="utf-8") as file:
        reader = csv.DictReader(file, delimiter="\t")
        for row in reader:
            if row["active"] != "1":
                continue
            if row["typeId"] != FSN_TYPE_ID:
                continue
            if row["conceptId"] not in active_concept_ids:
                continue

            semantic_tag = extract_hierarchy(row["term"])
            if semantic_tag:
                concept_to_semantic_tag[row["conceptId"]] = semantic_tag.lower().strip()

    # Second pass: collect all terms with their semantic tags
    terms: list[dict] = []
    seen = set()  # (concept_id, term) for deduplication

    with open(description_file, encoding="utf-8") as file:
        reader = csv.DictReader(file, delimiter="\t")
        for row in reader:
            concept_id = row["conceptId"]
            is_active = row["active"] == "1"
            is_active_concept = concept_id in active_concept_ids
            matches_language = row.get("languageCode", "en") == language

            if not (is_active and is_active_concept and matches_language):
                continue

            # Get semantic tag from lookup
            semantic_tag = concept_to_semantic_tag.get(concept_id)
            if not semantic_tag or semantic_tag not in semantic_tags:
                continue

            term = row["term"].strip()
            desc_type_id = row["typeId"]

            # Skip empty terms
            if not term:
                continue

            # Skip metadata concepts
            if concept_id.startswith("900000000000"):
                continue

            # Skip bracketed terms
            if term.startswith("["):
                continue

            # Clean FSN terms (strip semantic tag)
            if desc_type_id == FSN_TYPE_ID:
                term = strip_semantic_tag(term)

            # Skip synonyms with parentheses (noisy qualifiers)
            if desc_type_id == SYNONYM_TYPE_ID and has_parentheses(term):
                continue

            # Skip empty after cleaning
            if not term:
                continue

            # Deduplicate
            key = (concept_id, term)
            if key in seen:
                continue
            seen.add(key)

            terms.append(
                {
                    "concept_id": concept_id,
                    "term": term,
                    "desc_type_id": desc_type_id,
                    "semantic_tag": semantic_tag,
                }
            )

    return terms


def save_to_parquet(data: list[dict], output_path: str | Path) -> None:
    """
    Save list of dicts to parquet file.

    Args:
        data: List of dicts with consistent keys
        output_path: Path to output parquet file
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    table = pa.Table.from_pylist(data)
    pq.write_table(table, output_path)


def load_terms_from_parquet(parquet_path: str | Path) -> list[dict]:
    """
    Load SNOMED terms from parquet file.

    Reads the parquet file generated by extract_snomed_terms + save_to_parquet.

    Args:
        parquet_path: Path to terms.parquet file

    Returns:
        List of dicts with keys: concept_id, term, desc_type_id, semantic_tag

    Raises:
        FileNotFoundError: If parquet file doesn't exist
    """
    parquet_path = Path(parquet_path)
    if not parquet_path.exists():
        raise FileNotFoundError(f"Terms parquet not found: {parquet_path}")

    table = pq.read_table(parquet_path)
    return table.to_pylist()


# =============================================================================
# SNOMED RF2 Loading (for hierarchy traversal and annotation cleaning)
# =============================================================================


def load_snomed_concepts(path: str | Path) -> set[int]:
    """
    Load active SNOMED CT concept IDs from RF2 Concept file.

    Args:
        path: Path to sct2_Concept_*.txt file

    Returns:
        Set of active concept IDs as integers

    Raises:
        FileNotFoundError: If file doesn't exist
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"SNOMED concepts file not found: {path}")

    active_concepts = set()
    with open(path, encoding="utf-8") as file:
        reader = csv.DictReader(file, delimiter="\t")
        for row in reader:
            if row["active"] == "1":
                active_concepts.add(int(row["id"]))

    return active_concepts


def load_snomed_relationships(
    path: str | Path,
    active_concepts: set[int] | None = None,
    type_id: int | None = None,
) -> list[dict]:
    """
    Load SNOMED CT relationships from RF2 Relationship file.

    Args:
        path: Path to sct2_Relationship_*.txt file
        active_concepts: Optional set of active concept IDs to filter by
        type_id: Optional relationship type ID to filter by (e.g., ISA_RELATIONSHIP_TYPE)

    Returns:
        List of dicts with keys: source_id (int), destination_id (int), type_id (int)

    Raises:
        FileNotFoundError: If file doesn't exist
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"SNOMED relationships file not found: {path}")

    relationships = []
    with open(path, encoding="utf-8") as file:
        reader = csv.DictReader(file, delimiter="\t")
        for row in reader:
            if row["active"] != "1":
                continue

            source_id = int(row["sourceId"])
            destination_id = int(row["destinationId"])
            rel_type_id = int(row["typeId"])

            # Filter by type if specified
            if type_id is not None and rel_type_id != type_id:
                continue

            # Filter by active concepts if specified
            if active_concepts is not None and (
                source_id not in active_concepts or destination_id not in active_concepts
            ):
                continue

            relationships.append(
                {
                    "source_id": source_id,
                    "destination_id": destination_id,
                    "type_id": rel_type_id,
                }
            )

    return relationships


def build_parent_map(relationships: list[dict]) -> dict[int, set[int]]:
    """
    Build child -> parents mapping from IS-A relationships.

    Args:
        relationships: List of relationship dicts from load_snomed_relationships()

    Returns:
        Dict mapping child concept ID to set of parent concept IDs
    """
    parent_map: dict[int, set[int]] = {}
    for rel in relationships:
        child = rel["source_id"]
        parent = rel["destination_id"]
        if child not in parent_map:
            parent_map[child] = set()
        parent_map[child].add(parent)
    return parent_map


def get_descendants(root_id: int, parent_map: dict[int, set[int]]) -> set[int]:
    """
    Get all descendants of a concept using BFS traversal.

    Args:
        root_id: Root concept ID to find descendants of
        parent_map: Child -> parents mapping from build_parent_map()

    Returns:
        Set of all descendant concept IDs (not including root)
    """
    # Build reverse map: parent -> children
    child_map: dict[int, set[int]] = {}
    for child, parents in parent_map.items():
        for parent in parents:
            if parent not in child_map:
                child_map[parent] = set()
            child_map[parent].add(child)

    # BFS to find all descendants
    descendants = set()
    queue = [root_id]

    while queue:
        current = queue.pop(0)
        for child in child_map.get(current, set()):
            if child not in descendants:
                descendants.add(child)
                queue.append(child)

    return descendants


def get_clinical_hierarchy_sets(
    concept_file: str | Path,
    relationship_file: str | Path,
) -> tuple[set[int], set[int], set[int], set[int]]:
    """
    Load SNOMED RF2 files and compute the three clinical hierarchy sets.

    This is the core function for annotation cleaning - it identifies which
    concepts belong to Procedure, Clinical Finding, or Body Structure hierarchies.

    Args:
        concept_file: Path to sct2_Concept_*.txt file
        relationship_file: Path to sct2_Relationship_*.txt file

    Returns:
        Tuple of (active_concepts, procedure_set, finding_set, body_set)
        Each set contains concept IDs as integers.
    """
    # Load active concepts
    active_concepts = load_snomed_concepts(concept_file)

    # Load IS-A relationships
    relationships = load_snomed_relationships(
        relationship_file,
        active_concepts=active_concepts,
        type_id=ISA_RELATIONSHIP_TYPE,
    )

    # Build parent map
    parent_map = build_parent_map(relationships)

    # Compute hierarchy descendants
    procedure_set = get_descendants(PROCEDURE_ROOT, parent_map) | {PROCEDURE_ROOT}
    finding_set = get_descendants(CLINICAL_FINDING_ROOT, parent_map) | {CLINICAL_FINDING_ROOT}
    body_set = get_descendants(BODY_STRUCTURE_ROOT, parent_map) | {BODY_STRUCTURE_ROOT}

    return active_concepts, procedure_set, finding_set, body_set


def clean_annotations(
    annotations: list[dict],
    active_concepts: set[int],
    procedure_set: set[int],
    finding_set: set[int],
    body_set: set[int],
) -> list[dict]:
    """
    Filter annotations to keep only active concepts in clinical hierarchies.

    Removes annotations for:
    - Inactive/deprecated concepts
    - Concepts not in Procedure, Clinical Finding, or Body Structure hierarchies

    Args:
        annotations: List of annotation dicts with 'concept_id' key
        active_concepts: Set of active concept IDs
        procedure_set: Set of Procedure hierarchy concept IDs
        finding_set: Set of Clinical Finding hierarchy concept IDs
        body_set: Set of Body Structure hierarchy concept IDs

    Returns:
        Filtered list of annotations (original dicts, not copied)
    """
    cleaned = []
    for annotation in annotations:
        try:
            concept_id = int(annotation["concept_id"])
        except (ValueError, TypeError):
            continue

        # Skip inactive concepts
        if concept_id not in active_concepts:
            continue

        # Keep only concepts in clinical hierarchies
        if concept_id in procedure_set or concept_id in finding_set or concept_id in body_set:
            cleaned.append(annotation)

    return cleaned


# =============================================================================
# Helper Loaders (Entity Types)
# =============================================================================


def load_entity_types(path: str | Path) -> list[str]:
    """
    Load entity types from JSON file (e.g., for GLiNER).

    Args:
        path: Path to entity_types.json file

    Returns:
        List of entity type strings

    Raises:
        FileNotFoundError: If file doesn't exist
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Entity types file not found: {path}")

    with open(path, encoding="utf-8") as file:
        return json.load(file)


def save_annotations(annotations: list[dict], path: str | Path) -> None:
    """
    Save annotations to CSV file.

    Args:
        annotations: List of annotation dicts with note_id, start, end, concept_id
        path: Output path for CSV file
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = ["note_id", "start", "end", "concept_id"]
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(annotations)


# =============================================================================
# Surface Form Extraction (for Dictionary-based NER)
# =============================================================================


def extract_surface_forms(
    notes: list[dict],
    annotations: list[dict],
    min_length: int = 1,
) -> set[str]:
    """
    Extract unique surface forms from training annotations.

    Surface forms are normalized (whitespace collapsed) and lowercased.
    Used to build Aho-Corasick automaton for dictionary-based NER.

    Args:
        notes: List of note dicts with 'note_id' and 'text' keys
        annotations: List of annotation dicts with 'note_id', 'start', 'end' keys
        min_length: Minimum length of surface form to include (default: 1)

    Returns:
        Set of unique normalized lowercase surface forms
    """
    # Build note lookup
    note_text = {note["note_id"]: note["text"] for note in notes}

    surface_forms: set[str] = set()

    for annotation in annotations:
        text = note_text.get(annotation["note_id"], "")
        start = annotation["start"]
        end = annotation["end"]

        # Validate bounds
        if start < 0 or end > len(text) or start >= end:
            continue

        # Extract and normalize mention
        mention = text[start:end]
        # Normalize whitespace and lowercase
        normalized = re.sub(r"\s+", " ", mention).strip().lower()

        if len(normalized) >= min_length and normalized:
            surface_forms.add(normalized)

    return surface_forms


# =============================================================================
# PhysioNet Clinical Notes and Annotations
# =============================================================================


def load_notes(path: str | Path) -> list[dict]:
    """
    Load clinical notes from PhysioNet CSV file.

    Reads MIMIC-IV clinical notes with columns: note_id, text

    Args:
        path: Path to notes CSV file (e.g., mimic-iv_notes_training_set.csv)

    Returns:
        List of dicts with keys: note_id (str), text (str)

    Raises:
        FileNotFoundError: If CSV file doesn't exist
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Notes file not found: {path}")

    notes = []
    with open(path, encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            notes.append(
                {
                    "note_id": str(row["note_id"]),
                    "text": row["text"],
                }
            )

    return notes


def load_annotations(path: str | Path) -> list[dict]:
    """
    Load span annotations from PhysioNet CSV file.

    Reads annotation file with columns: note_id, start, end, concept_id

    Args:
        path: Path to annotations CSV file (e.g., train_annotations.csv)

    Returns:
        List of dicts with keys: note_id (str), start (int), end (int), concept_id (str)

    Raises:
        FileNotFoundError: If CSV file doesn't exist
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Annotations file not found: {path}")

    annotations = []
    with open(path, encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            annotations.append(
                {
                    "note_id": str(row["note_id"]),
                    "start": int(row["start"]),
                    "end": int(row["end"]),
                    "concept_id": str(row["concept_id"]),
                }
            )

    return annotations


def create_note_text_lookup(notes: list[dict]) -> dict[str, str]:
    """
    Create a note_id -> text mapping for fast lookup.

    Args:
        notes: List of note dicts from load_notes()

    Returns:
        Dict mapping note_id to text content
    """
    return {note["note_id"]: note["text"] for note in notes}


def extract_mention_text(text: str, start: int, end: int) -> str | None:
    """
    Extract mention text from note with bounds checking.

    Args:
        text: Full note text
        start: Start character offset
        end: End character offset

    Returns:
        Extracted text slice, or None if bounds are invalid
    """
    if start < 0 or end < 0 or start >= end or end > len(text):
        return None
    return text[start:end]


# =============================================================================
# Stage 2: Extended RF2 Loading for Ontology Context
# =============================================================================


def is_fsn_pattern(term: str) -> bool:
    """
    Check if a term looks like a Fully Specified Name (FSN).

    FSNs have a semantic tag in parentheses at the end, e.g.:
    - "Myocardial infarction (disorder)"
    - "Heart (body structure)"

    This is used to filter out synonyms that accidentally contain
    semantic tag-like patterns.

    Args:
        term: Term string to check

    Returns:
        True if term matches FSN pattern with known semantic tag
    """
    match = re.search(r"\(([^)]+)\)\s*$", term)
    if match:
        tag = match.group(1).lower().strip()
        return tag in DEFAULT_SEMANTIC_TAGS
    return False


def load_snomed_rf2_data(
    relationship_file: str | Path,
    description_file: str | Path,
    text_definition_file: str | Path | None = None,
) -> tuple[list[dict], dict[str, str], dict[str, str]]:
    """
    Load SNOMED RF2 data for generating ontology pseudo-sentences.

    Loads relationships, builds description lookup, and optionally loads
    text definitions. This provides the data needed to generate rich
    ontological context for vector indexing.

    Args:
        relationship_file: Path to sct2_Relationship_*.txt file
        description_file: Path to sct2_Description_*.txt file
        text_definition_file: Optional path to sct2_TextDefinition_*.txt file

    Returns:
        Tuple of (relationships, desc_lookup, text_defs):
        - relationships: List of dicts with sourceId, destinationId, typeId
        - desc_lookup: Dict mapping concept_id to preferred term
        - text_defs: Dict mapping concept_id to text definition (if available)

    Example:
        >>> rels, descs, defs = load_snomed_rf2_data(rel_path, desc_path, def_path)
        >>> descs["22298006"]  # Myocardial infarction concept
        'Myocardial infarction'
    """
    from .constants import INFERRED_RELATIONSHIP_TYPE, RELATIONSHIP_TYPES

    relationship_file = Path(relationship_file)
    description_file = Path(description_file)

    # Load relationships filtered by type
    relationships = []
    with open(relationship_file, encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            if row.get("active") != "1":
                continue
            if row.get("characteristicTypeId") != INFERRED_RELATIONSHIP_TYPE:
                continue
            type_id = row.get("typeId")
            if type_id not in RELATIONSHIP_TYPES:
                continue
            relationships.append(
                {
                    "sourceId": row["sourceId"],
                    "destinationId": row["destinationId"],
                    "typeId": type_id,
                }
            )

    # Load descriptions and build lookup (concept_id -> preferred term)
    desc_lookup: dict[str, str] = {}

    # First pass: get FSNs (strip semantic tag)
    with open(description_file, encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            if row.get("active") != "1":
                continue
            if row.get("typeId") != FSN_TYPE_ID:
                continue
            concept_id = row["conceptId"]
            term = row.get("term", "").strip()
            if term:
                # Strip semantic tag from FSN
                clean_term = strip_semantic_tag(term)
                if clean_term:
                    desc_lookup[concept_id] = clean_term

    # Second pass: prefer shorter synonyms if available
    with open(description_file, encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            if row.get("active") != "1":
                continue
            if row.get("typeId") != SYNONYM_TYPE_ID:
                continue
            concept_id = row["conceptId"]
            term = row.get("term", "").strip()

            # Skip FSN-like synonyms and very long terms
            if is_fsn_pattern(term):
                continue
            if len(term) > 100:
                continue
            if term:
                desc_lookup[concept_id] = term

    # Load text definitions (optional)
    text_defs: dict[str, str] = {}
    if text_definition_file:
        text_definition_file = Path(text_definition_file)
        if text_definition_file.exists():
            with open(text_definition_file, encoding="utf-8") as f:
                reader = csv.DictReader(f, delimiter="\t")
                for row in reader:
                    if row.get("active") != "1":
                        continue
                    concept_id = row["conceptId"]
                    if concept_id in text_defs:
                        continue  # Keep first definition
                    definition = row.get("term", "").strip()
                    # Truncate very long definitions
                    if len(definition) > 300:
                        definition = definition[:297] + "..."
                    if definition:
                        text_defs[concept_id] = definition

    return relationships, desc_lookup, text_defs
