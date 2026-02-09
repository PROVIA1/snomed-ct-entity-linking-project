"""
Clean Annotations Script
========================
Filters annotations to remove inactive/deprecated concepts using SNOMED RF2 files.

Automatically processes train_annotations.csv and test_annotations.csv if they exist.
Keeps only concepts in Clinical finding, Procedure, or Body structure hierarchies.

Output: {split}_annotations_cleaned.csv (note_id, start, end, concept_id)
"""

import os
from collections import defaultdict
from glob import glob

import pandas as pd

# Paths
SNOMED_RF2_DIR = "research/data/snomedgraph/SnomedCT_InternationalRF2_PRODUCTION_20251101T120000Z/Snapshot/Terminology"
ANNOTATION_FILES = {
    "train": ("research/data/train_annotations.csv", "research/data/train_annotations_cleaned.csv"),
    "test": ("research/data/test_annotations.csv", "research/data/test_annotations_cleaned.csv"),
}

# SNOMED hierarchy roots
BODY_ID = 123037004   # Body structure
PROC_ID = 71388002    # Procedure
FIND_ID = 404684003   # Clinical finding
ISA_TYPE = 116680003  # IS-A relationship type


def find_rf2_file(pattern: str) -> str:
    """Find RF2 file matching pattern."""
    matches = glob(os.path.join(SNOMED_RF2_DIR, pattern))
    if not matches:
        raise FileNotFoundError(f"No RF2 file matching: {pattern}")
    return matches[0]


def load_active_concepts() -> set:
    """Load set of active concept IDs from RF2 Concept file."""
    concept_file = find_rf2_file("sct2_Concept_*.txt")
    print(f"  Loading: {os.path.basename(concept_file)}")

    df = pd.read_csv(concept_file, sep="\t", dtype={"id": str, "active": int})
    active = set(df[df["active"] == 1]["id"].astype(int))
    print(f"  Active concepts: {len(active):,}")
    return active


def build_parent_map(active_concepts: set) -> dict:
    """Build child->parents mapping from RF2 Relationship file."""
    rel_file = find_rf2_file("sct2_Relationship_*.txt")
    print(f"  Loading: {os.path.basename(rel_file)}")

    df = pd.read_csv(rel_file, sep="\t", dtype={
        "sourceId": str, "destinationId": str, "typeId": str, "active": int
    })

    # Filter to active IS-A relationships
    isa = df[(df["active"] == 1) & (df["typeId"].astype(int) == ISA_TYPE)]

    parent_map = defaultdict(set)
    for _, row in isa.iterrows():
        child = int(row["sourceId"])
        parent = int(row["destinationId"])
        if child in active_concepts and parent in active_concepts:
            parent_map[child].add(parent)

    print(f"  IS-A relationships: {sum(len(v) for v in parent_map.values()):,}")
    return parent_map


def get_descendants(root_id: int, parent_map: dict) -> set:
    """Get all descendants of a concept using BFS."""
    # Build child map (reverse of parent map)
    child_map = defaultdict(set)
    for child, parents in parent_map.items():
        for parent in parents:
            child_map[parent].add(child)

    descendants = set()
    queue = [root_id]

    while queue:
        current = queue.pop(0)
        for child in child_map.get(current, []):
            if child not in descendants:
                descendants.add(child)
                queue.append(child)

    return descendants


def clean_annotations(annotations_df, proc_set, find_set, body_set, active_concepts):
    """Filter annotations to keep only concepts in the 3 main hierarchies."""

    def get_type(concept_id):
        try:
            cid = int(concept_id)
        except (ValueError, TypeError):
            return None

        if cid not in active_concepts:
            return None
        if cid in proc_set:
            return "proc"
        if cid in body_set:
            return "body"
        if cid in find_set:
            return "find"
        return None

    annotations_df = annotations_df.copy()
    annotations_df["_type"] = annotations_df["concept_id"].apply(get_type)

    cleaned = annotations_df[annotations_df["_type"].notna()][
        ["note_id", "start", "end", "concept_id"]
    ].copy()

    removed = len(annotations_df) - len(cleaned)
    return cleaned, removed


def main():
    print("=" * 70)
    print("CLEAN ANNOTATIONS - Remove Inactive/Deprecated Concepts")
    print("=" * 70)

    # Check which annotation files exist
    files_to_process = []
    for split, (input_path, output_path) in ANNOTATION_FILES.items():
        if os.path.exists(input_path):
            files_to_process.append((split, input_path, output_path))
            print(f"  Found: {input_path}")
        else:
            print(f"  Not found: {input_path}")

    if not files_to_process:
        print("\nNo annotation files found. Nothing to do.")
        return

    # Load SNOMED data from RF2 files
    print(f"\nLoading SNOMED RF2 files from: {SNOMED_RF2_DIR}")

    active_concepts = load_active_concepts()
    parent_map = build_parent_map(active_concepts)

    # Compute hierarchy descendants
    print("\nComputing concept hierarchies...")
    find_set = get_descendants(FIND_ID, parent_map) | {FIND_ID}
    proc_set = get_descendants(PROC_ID, parent_map) | {PROC_ID}
    body_set = get_descendants(BODY_ID, parent_map) | {BODY_ID}

    print(f"  Clinical finding: {len(find_set):,}")
    print(f"  Procedure:        {len(proc_set):,}")
    print(f"  Body structure:   {len(body_set):,}")

    # Process each file
    print("\n" + "=" * 70)
    print("PROCESSING ANNOTATIONS")
    print("=" * 70)

    for split, input_path, output_path in files_to_process:
        print(f"\n{split.upper()}:")
        print(f"  Input:  {input_path}")

        annotations_df = pd.read_csv(input_path)
        print(f"  Loaded: {len(annotations_df):,} annotations")

        cleaned_df, removed = clean_annotations(
            annotations_df, proc_set, find_set, body_set, active_concepts
        )

        cleaned_df.to_csv(output_path, index=False)
        print(f"  Kept:    {len(cleaned_df):,} annotations")
        print(f"  Removed: {removed:,} (inactive/deprecated)")
        print(f"  Saved:   {output_path}")

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)


if __name__ == "__main__":
    main()

# python research/scripts/stage_1/concept_type-extraction.py
