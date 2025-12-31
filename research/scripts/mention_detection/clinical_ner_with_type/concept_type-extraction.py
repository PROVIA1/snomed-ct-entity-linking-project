"""
SNOMED Concept Type Extraction Script
======================================
This script extracts concept types from the SNOMED graph and maps them to annotations.

It uses SNOMED hierarchy roots (Clinical finding, Procedure, Body structure)
and SG.get_descendants(), similar to the SNOMED challenge baseline code.

Output:
- annotations_with_types: annotations + graph_type + semantic_tag + fsn
- concept_type_df: mapping concept_id -> graph_type + semantic_tag + fsn + synonyms
"""

import sys, os
import pandas as pd
import re
import argparse

def parse_args():
    p = argparse.ArgumentParser(
        description="Extract SNOMED concept types from a serialized graph and merge into annotations CSV."
    )

    # Either choose a split (train/test) OR pass a specific annotations file path
    p.add_argument(
        "--split",
        choices=["train", "test"],
        default="train",
        help="Which dataset split to run on. Used to build default input/output paths.",
    )
    p.add_argument(
        "--annotations",
        default=None,
        help="Path to annotations CSV. If provided, overrides --split default annotations path.",
    )

    # Graph file (usually constant)
    p.add_argument(
        "--graph",
        default="research/data/snomedgraph/full_concept_graph.gml",
        help="Path to serialized SNOMED graph file (.gml).",
    )

    # Optional explicit outputs. If not provided, will be derived from split.
    p.add_argument("--out-annotations", default=None, help="Output CSV for annotations_with_types.")
    p.add_argument("--out-mapping", default=None, help="Output CSV for concept_type_mapping.")
    p.add_argument("--out-cleaned", default=None, help="Output CSV for cleaned annotations.")
    p.add_argument("--out-inactive", default=None, help="Output CSV for inactive concept ids.")
    p.add_argument("--out-inactive-unique", default=None, help="Output CSV for unique inactive concept ids.")

    return p.parse_args()


args = parse_args()

# ---------------------------------------------------------------------------
#if you run with no args, it's train paths.
# ---------------------------------------------------------------------------
split = args.split

ANNOTATIONS_FILE = args.annotations or f"research/data/{split}_annotations.csv"
GRAPH_FILE = args.graph

OUTPUT_ANNOTATIONS = args.out_annotations or f"research/data/{split}_annotations_with_types.csv"
OUTPUT_MAPPING = args.out_mapping or "research/data/concept_type_mapping.csv"

CLEANED_OUTPUT = args.out_cleaned or f"research/data/{split}_annotations_cleaned.csv"
INACTIVE_OUTPUT = args.out_inactive or f"research/data/{split}_inactive_concept_ids.csv"
UNIQUE_INACTIVE_OUTPUT = args.out_inactive_unique or f"research/data/{split}_inactive_concept_ids_unique.csv"


# Add path to research/scripts so we can import load_snomed_graph.py
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "../../"))
sys.path.append(PARENT_DIR)

from load_snomed_graph import load_snomed_from_serialized



# SNOMED hierarchy roots (same as in the other team’s code)
BODY_ID = 123037004   # Body structure
PROC_ID = 71388002    # Procedure
FIND_ID = 404684003   # Clinical finding


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def extract_semantic_tag(fsn: str):
    """
    Extract the semantic tag from FSN (Fully Specified Name).

    FSN format: 'Term (semantic_tag)'
    """
    if not fsn or not isinstance(fsn, str):
        return None

    match = re.search(r"\(([^)]+)\)$", fsn)
    if match:
        return match.group(1).strip()
    return None


def descendants_to_id_set(descendants):
    """
    Convert SG.get_descendants(...) output to a set of integer concept IDs.

    In some implementations, descendants may be:
      - plain ints
      - objects with .sctid
      - something else indexable

    This function tries to be robust.
    """
    ids = set()
    for d in descendants:
        # Already an int
        if isinstance(d, int):
            ids.add(d)
            continue

        # Has sctid attribute (
        sctid = getattr(d, "sctid", None)
        if sctid is not None:
            try:
                ids.add(int(sctid))
                continue
            except (ValueError, TypeError):
                pass

        # Fallback: try direct int cast
        try:
            ids.add(int(d))
        except (ValueError, TypeError):
            # If totally unusable, skip
            continue

    return ids


# ============================================================================
# MAIN PROCESSING
# ============================================================================

print("\nLoading SNOMED graph...")
if not os.path.exists(GRAPH_FILE):
    raise FileNotFoundError(f"SNOMED graph file not found: {GRAPH_FILE}")

try:
    SG = load_snomed_from_serialized(GRAPH_FILE)
    print("✓ SNOMED graph loaded.")
    print(f"  Nodes: {len(SG.G.nodes):,}")
    print(f"  Edges: {len(SG.G.edges):,}")
except Exception as e:
    print("✗ ERROR loading SNOMED graph:")
    raise e

# --------------------------------------------------------------------------
# Precompute hierarchy-based type sets (like their get_syn(), but for IDs)
# --------------------------------------------------------------------------
print("\nComputing descendants for main hierarchies (Clinical finding / Procedure / Body structure)...")

find_desc = descendants_to_id_set(SG.get_descendants(FIND_ID)) | {FIND_ID}
proc_desc = descendants_to_id_set(SG.get_descendants(PROC_ID)) | {PROC_ID}
body_desc = descendants_to_id_set(SG.get_descendants(BODY_ID)) | {BODY_ID}

print(f"  Clinical finding concepts: {len(find_desc):,}")
print(f"  Procedure concepts:        {len(proc_desc):,}")
print(f"  Body structure concepts:   {len(body_desc):,}")

def get_graph_type_from_hierarchy(cid: int) -> str:
    """
    Determine high-level type from SNOMED graph hierarchy:
      - Clinical finding
      - Procedure
      - Body structure
      - Other
    """
    if cid in proc_desc:
        return "Procedure"
    if cid in body_desc:
        return "Body structure"
    if cid in find_desc:
        return "Clinical finding"
    return "Other"


# --------------------------------------------------------------------------
# Load annotations
# --------------------------------------------------------------------------
print(f"\nLoading annotations from: {ANNOTATIONS_FILE}")
annotations_df = pd.read_csv(ANNOTATIONS_FILE)
print(f"✓ Loaded {len(annotations_df):,} annotations")

unique_concept_ids = annotations_df["concept_id"].unique()
print(f"✓ Found {len(unique_concept_ids):,} unique concept IDs")

# Quick type check
print("\nData type diagnostics:")
print(f"  annotations_df['concept_id'] dtype: {annotations_df['concept_id'].dtype}")
sample_node_id = next(iter(SG.G.nodes))
print(f"  SG.G node ID type: {type(sample_node_id)} (sample: {sample_node_id})")
sample_annotation_id = unique_concept_ids[0]
print(f"  annotations concept_id type: {type(sample_annotation_id)} (sample: {sample_annotation_id})")

# --------------------------------------------------------------------------
# Extract types using the graph (plus semantic tag for extra info)
# --------------------------------------------------------------------------
print("\nExtracting concept types from graph...")
concept_type_mapping = {}
missing_concepts = []

for i, concept_id in enumerate(unique_concept_ids):
    if (i + 1) % 500 == 0:
        print(
            f"  Progress: {i + 1:,}/{len(unique_concept_ids):,} "
            f"({100 * (i + 1) / len(unique_concept_ids):.1f}%)"
        )

    # Convert to int to match graph node IDs
    try:
        cid = int(concept_id)
    except (ValueError, TypeError):
        print(f"  Warning: Could not convert concept_id {concept_id} to int")
        missing_concepts.append(concept_id)
        concept_type_mapping[concept_id] = {
            "graph_type": None,
            "semantic_tag": None,
            "fsn": None,
            "synonyms": None,
        }
        continue

    if cid in SG.G.nodes:
        node_data = SG.G.nodes[cid]
        fsn = node_data.get("fsn", "")
        synonyms = node_data.get("synonyms", [])

        graph_type = get_graph_type_from_hierarchy(cid)
        semantic_tag = extract_semantic_tag(fsn)

        concept_type_mapping[concept_id] = {
            "graph_type": graph_type,
            "semantic_tag": semantic_tag,
            "fsn": fsn,
            "synonyms": ", ".join(synonyms) if isinstance(synonyms, list) else str(synonyms),
        }
    else:
        missing_concepts.append(concept_id)
        concept_type_mapping[concept_id] = {
            "graph_type": None,
            "semantic_tag": None,
            "fsn": None,
            "synonyms": None,
        }

print(f"\n✓ Successfully mapped {len(unique_concept_ids) - len(missing_concepts):,} concepts")
print(f"✗ Missing from graph: {len(missing_concepts):,} concepts")
if missing_concepts:
    print(f"  First 10 missing concept IDs: {missing_concepts[:10]}")

successful_graph_types = sum(
    1 for v in concept_type_mapping.values() if v["graph_type"] is not None
)
print(f"\n✓ Concepts with graph-based type: {successful_graph_types:,}")
print(f"✗ Concepts without graph-based type: {len(concept_type_mapping) - successful_graph_types:,}")

# --------------------------------------------------------------------------
# Build mapping DataFrame
# --------------------------------------------------------------------------
print("\nCreating concept type mapping DataFrame...")
concept_type_df = pd.DataFrame(
    [
        {
            "concept_id": cid,
            "graph_type": data["graph_type"],
            "semantic_tag": data["semantic_tag"],
            "fsn": data["fsn"],
            "synonyms": data["synonyms"],
        }
        for cid, data in concept_type_mapping.items()
    ]
)

# --------------------------------------------------------------------------
# Merge with annotations
# --------------------------------------------------------------------------
print("Merging concept types with annotations...")
annotations_with_types = annotations_df.merge(
    concept_type_df[["concept_id", "graph_type", "semantic_tag", "fsn"]],
    on="concept_id",
    how="left",
)

# --------------------------------------------------------------------------
# Stats
# --------------------------------------------------------------------------
print("\n" + "=" * 70)
print("GRAPH-BASED TYPE DISTRIBUTION")
print("=" * 70)

gt_counts = annotations_with_types["graph_type"].value_counts(dropna=False)
for gt, count in gt_counts.items():
    pct = 100 * count / len(annotations_with_types)
    print(f"  {str(gt):>20}: {count:>8,} ({pct:5.2f}%)")

print("\nSEMANTIC TAG DISTRIBUTION (from FSN):")
st_counts = annotations_with_types["semantic_tag"].value_counts(dropna=False)
for st, count in st_counts.items():
    pct = 100 * count / len(annotations_with_types)
    print(f"  {str(st):>25}: {count:>8,} ({pct:5.2f}%)")

print(f"\nTotal annotations: {len(annotations_with_types):,}")
print(f"Unique concepts: {annotations_with_types['concept_id'].nunique():,}")
print(f"Graph types (unique): {annotations_with_types['graph_type'].nunique():,}")
print(f"Semantic tags (unique): {annotations_with_types['semantic_tag'].nunique():,}")

print("\n" + "=" * 70)
print("SAMPLE CONCEPTS BY GRAPH TYPE")
print("=" * 70)

for gt in sorted(concept_type_df["graph_type"].dropna().unique()):
    print(f"\n{gt.upper()}:")
    samples = concept_type_df[concept_type_df["graph_type"] == gt].head(3)
    for _, row in samples.iterrows():
        print(f"  {row['concept_id']:>10} | {row['fsn']}  ({row['semantic_tag']})")

# --------------------------------------------------------------------------
# Save
# --------------------------------------------------------------------------
print("\n" + "=" * 70)
print("SAVING OUTPUT FILES")
print("=" * 70)

annotations_with_types.to_csv(OUTPUT_ANNOTATIONS, index=False)
print(f"✓ Saved: {OUTPUT_ANNOTATIONS}")
print(f"  ({len(annotations_with_types):,} rows)")

# Normalize "empty" graph_type values: treat "", "   " as missing (NaN)
annotations_with_types["graph_type"] = (
    annotations_with_types["graph_type"]
    .astype("string")
    .str.strip()
    .replace({"": pd.NA})
)

# Rows where graph_type is missing (NaN after normalization)
inactive_df = annotations_with_types.loc[
    annotations_with_types["graph_type"].isna(),
    ["note_id", "start", "end", "concept_id"],
].copy()

# Rows where graph_type is present
cleaned_df = annotations_with_types.loc[
    annotations_with_types["graph_type"].notna()
].copy()

# Save both
cleaned_df.to_csv(CLEANED_OUTPUT, index=False)
print(f"✓ Saved: {CLEANED_OUTPUT}  ({len(cleaned_df):,} rows)")

inactive_df.to_csv(INACTIVE_OUTPUT, index=False)
print(f"✓ Saved: {INACTIVE_OUTPUT}  ({len(inactive_df):,} rows)")

# --------------------------------------------------------------------------
# UNIQUE inactive concept IDs
# --------------------------------------------------------------------------

unique_inactive_concepts = (
    inactive_df[["concept_id"]]
    .drop_duplicates()
    .sort_values("concept_id")
)

unique_inactive_concepts.to_csv(UNIQUE_INACTIVE_OUTPUT, index=False)
print(
    f"✓ Saved: {UNIQUE_INACTIVE_OUTPUT} "
    f"({len(unique_inactive_concepts):,} unique concept_ids)"
)


concept_type_df.to_csv(OUTPUT_MAPPING, index=False)
print(f"✓ Saved: {OUTPUT_MAPPING}")
print(f"  ({len(concept_type_df):,} rows)")

print("\n" + "=" * 70)
print("SAMPLE OUTPUT (First 15 annotations)")
print("=" * 70)
print(
    annotations_with_types[
        ["note_id", "start", "end", "concept_id", "graph_type", "semantic_tag", "fsn"]
    ]
    .head(15)
    .to_string(index=False)
)

print("\n" + "=" * 70)
print("COMPLETED SUCCESSFULLY")
print("=" * 70)
print("\nDataFrames created:")
print("  - annotations_with_types: annotations + graph_type + semantic_tag + fsn")
print("  - concept_type_df: concept_id -> graph_type + semantic_tag + fsn + synonyms")
print("  - annotations_cleaned: annotations with inactive concept_ids removed")
print("  - inactive_concept_ids: inactive concept ids")
print("  - inactive_concept_ids_unique: unique list of inactive concept_id values")

# which concept_ids are missing
none_ids = concept_type_df.loc[
    concept_type_df["graph_type"].isna(), "concept_id"
].unique()

print("Number of missing concepts:", len(none_ids))
print("First 20 missing concept_ids:", none_ids[:20])

#clean train 
# python research/scripts/mention_detection/clinical_ner_with_type/concept_type-extraction.py
#clean test
# python research/scripts/mention_detection/clinical_ner_with_type/concept_type-extraction.py --split test
