from pathlib import Path
import csv
import json
import re
import sys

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

HIERARCHY_PATTERN = re.compile(r'\(([^()]+)\)$')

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
    with open(concept_file, 'r', encoding='utf-8') as file:
        reader = csv.DictReader(file, delimiter='\t')
        for row in reader:
            if row['active'] == '1':
                active_concept_ids.add(row['id'])

    # First pass: build concept_id -> semantic_tag lookup from FSN terms
    concept_to_semantic_tag: dict[str, str] = {}
    with open(description_file, 'r', encoding='utf-8') as file:
        reader = csv.DictReader(file, delimiter='\t')
        for row in reader:
            if row['active'] != '1':
                continue
            if row['typeId'] != FSN_TYPE_ID:
                continue
            if row['conceptId'] not in active_concept_ids:
                continue

            semantic_tag = extract_hierarchy(row['term'])
            if semantic_tag:
                concept_to_semantic_tag[row['conceptId']] = semantic_tag.lower().strip()

    # Second pass: collect all terms with their semantic tags
    terms: list[dict] = []
    seen = set()  # (concept_id, term) for deduplication

    with open(description_file, 'r', encoding='utf-8') as file:
        reader = csv.DictReader(file, delimiter='\t')
        for row in reader:
            concept_id = row['conceptId']
            is_active = row['active'] == '1'
            is_active_concept = concept_id in active_concept_ids
            matches_language = row.get('languageCode', 'en') == language

            if not (is_active and is_active_concept and matches_language):
                continue

            # Get semantic tag from lookup
            semantic_tag = concept_to_semantic_tag.get(concept_id)
            if not semantic_tag or semantic_tag not in semantic_tags:
                continue

            term = row['term'].strip()
            desc_type_id = row['typeId']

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

            terms.append({
                "concept_id": concept_id,
                "term": term,
                "desc_type_id": desc_type_id,
                "semantic_tag": semantic_tag,
            })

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
    with open(path, 'r', encoding='utf-8') as file:
        reader = csv.DictReader(file)
        for row in reader:
            notes.append({
                'note_id': str(row['note_id']),
                'text': row['text'],
            })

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
    with open(path, 'r', encoding='utf-8') as file:
        reader = csv.DictReader(file)
        for row in reader:
            annotations.append({
                'note_id': str(row['note_id']),
                'start': int(row['start']),
                'end': int(row['end']),
                'concept_id': str(row['concept_id']),
            })

    return annotations


def create_note_text_lookup(notes: list[dict]) -> dict[str, str]:
    """
    Create a note_id -> text mapping for fast lookup.

    Args:
        notes: List of note dicts from load_notes()

    Returns:
        Dict mapping note_id to text content
    """
    return {note['note_id']: note['text'] for note in notes}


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

