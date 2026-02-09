#!/usr/bin/env python3
"""
Stage 2 Pipeline Orchestrator: SNOMED Entity Linking.

This script orchestrates the full stage 2 pipeline:
1. Starts Qdrant (checks if running)
2. Ensures terms.parquet exists (extracts SNOMED terms if not)
3. Ensures Qdrant collection exists (indexes if not)
4. Links stage 1 predictions to SNOMED concepts

Usage:
    # Full pipeline mode with default linker (KRISSBERT)
    python run_stage2_pipeline.py
    python run_stage2_pipeline.py --input path/to/predictions.csv

    # Choose linker model
    python run_stage2_pipeline.py --linker-model sapbert
    python run_stage2_pipeline.py --linker-model krissbert

    # Text mode - link a single term/phrase to SNOMED
    python run_stage2_pipeline.py --text "myocardial infarction"
    python run_stage2_pipeline.py --text "chest pain" --topk 5
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

# Path configuration
STAGE2_DIR = Path(__file__).parent
PROJECT_ROOT = STAGE2_DIR.parent.parent.parent  # research/scripts/stage_2 -> project root

# Add parent directory to path for config import
sys.path.insert(0, str(STAGE2_DIR.parent))
from config import load_config, get_terms_parquet_path, get_physionet_paths, get_infrastructure_config

# Load configuration (validates all required data files)
config = load_config()

# Paths from config
TERMS_PARQUET = get_terms_parquet_path(config)
physionet = get_physionet_paths(config)
TEST_NOTES = physionet["test_notes"]

infra = get_infrastructure_config(config)
QDRANT_URL = infra["qdrant_url"]
QDRANT_COLLECTION = infra["qdrant_collection"]

# Stage 1 input/output paths
STAGE1_OUTPUT_DIR = PROJECT_ROOT / "research" / "results" / "stage1_output"
DEFAULT_NER_MODEL = "gatortron"
STAGE1_PREDICTIONS = STAGE1_OUTPUT_DIR / f"merged_dict_{DEFAULT_NER_MODEL}.csv"

# Stage 2 output
STAGE2_OUTPUT_DIR = PROJECT_ROOT / "research" / "results" / "stage2_output"

# Qdrant configuration (override config value for linker flexibility)
QDRANT_URL = "http://localhost:6333"

# Linker model configurations
LINKER_CONFIG = {
    "krissbert": {
        "collection": "snomed_krissbert",
        "index_script": STAGE2_DIR / "index_qdrant_krissbert.py",
        "linker_script": STAGE2_DIR / "krissbert_linker.py",
        "hf_model": "microsoft/BiomedNLP-KRISSBERT-PubMed-UMLS-EL",
    },
    "sapbert": {
        "collection": "snomed_terms_sapbert_meanpool",
        "index_script": STAGE2_DIR / "index_qdrant_sapbert_meanpool.py",
        "linker_script": STAGE2_DIR / "sapbert_linker.py",
        "hf_model": "cambridgeltl/SapBERT-from-PubMedBERT-fulltext",
    },
}

DEFAULT_LINKER_MODEL = "krissbert"

# Scripts
EXTRACT_TERMS_SCRIPT = STAGE2_DIR / "extract_snomed_terms.py"


def print_header(text: str):
    """Print a section header."""
    print(f"\n{'='*70}")
    print(f"  {text}")
    print(f"{'='*70}")


def run_cmd(cmd: list, desc: str, cwd: Path = None) -> bool:
    """Run a command and return success status."""
    print(f"\n{desc}")
    print(f"  Command: {' '.join(str(c) for c in cmd)}")
    result = subprocess.run(cmd, cwd=cwd)
    if result.returncode != 0:
        print(f"  ERROR: Command failed with code {result.returncode}")
        return False
    return True


def check_qdrant_running() -> bool:
    """Check if Qdrant is running and accessible."""
    try:
        from qdrant_client import QdrantClient
        client = QdrantClient(url=QDRANT_URL, timeout=5)
        client.get_collections()
        return True
    except Exception:
        return False


def start_qdrant_docker() -> bool:
    """Start Qdrant using Docker."""
    print("Starting Qdrant via Docker...")

    # Check if docker is available
    result = subprocess.run(["docker", "--version"], capture_output=True)
    if result.returncode != 0:
        print("  ERROR: Docker not found. Please install Docker or start Qdrant manually.")
        return False

    # Check if qdrant container already exists
    result = subprocess.run(
        ["docker", "ps", "-a", "--filter", "name=qdrant", "--format", "{{.Names}}"],
        capture_output=True,
        text=True,
    )

    if "qdrant" in result.stdout:
        # Container exists, try to start it
        print("  Found existing qdrant container, starting...")
        subprocess.run(["docker", "start", "qdrant"], capture_output=True)
    else:
        # Create and start new container
        print("  Creating new qdrant container...")
        cmd = [
            "docker", "run", "-d",
            "--name", "qdrant",
            "-p", "6333:6333",
            "-p", "6334:6334",
            "-v", f"{PROJECT_ROOT / 'qdrant_storage'}:/qdrant/storage",
            "qdrant/qdrant"
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"  ERROR: Failed to start Qdrant: {result.stderr}")
            return False

    # Wait for Qdrant to be ready
    print("  Waiting for Qdrant to be ready...")
    for i in range(30):
        time.sleep(1)
        if check_qdrant_running():
            print("  Qdrant is ready!")
            return True
        if i % 5 == 0:
            print(f"  Waiting... ({i}s)")

    print("  ERROR: Qdrant did not become ready in time")
    return False


def check_collection_exists(linker_model: str) -> bool:
    """Check if the Qdrant collection exists and has data."""
    collection_name = LINKER_CONFIG[linker_model]["collection"]
    try:
        from qdrant_client import QdrantClient
        client = QdrantClient(url=QDRANT_URL, timeout=30)
        info = client.get_collection(collection_name)
        if info.points_count > 0:
            print(f"  Collection '{collection_name}' exists with {info.points_count:,} points")
            return True
        else:
            print(f"  Collection '{collection_name}' exists but is empty")
            return False
    except Exception as e:
        print(f"  Collection '{collection_name}' not found: {e}")
        return False


def ensure_terms_parquet() -> bool:
    """Ensure terms.parquet exists, create if not."""
    print_header("Step 1: Check/Extract SNOMED Terms")

    if TERMS_PARQUET.exists():
        import pandas as pd
        df = pd.read_parquet(TERMS_PARQUET)
        print(f"  terms.parquet exists with {len(df):,} terms")
        return True

    print(f"  terms.parquet not found, extracting...")

    if not EXTRACT_TERMS_SCRIPT.exists():
        print(f"  ERROR: Extract script not found: {EXTRACT_TERMS_SCRIPT}")
        return False

    return run_cmd(
        ["python", str(EXTRACT_TERMS_SCRIPT)],
        "Extracting SNOMED terms...",
        cwd=PROJECT_ROOT,
    )


def ensure_qdrant_collection(linker_model: str) -> bool:
    """Ensure Qdrant collection exists and is indexed."""
    config = LINKER_CONFIG[linker_model]
    collection_name = config["collection"]
    index_script = config["index_script"]

    print_header(f"Step 2: Check/Create Qdrant Collection ({linker_model})")

    if check_collection_exists(linker_model):
        return True

    print(f"  Collection '{collection_name}' not found or empty, indexing...")

    if not index_script.exists():
        print(f"  ERROR: Index script not found: {index_script}")
        return False

    if not TERMS_PARQUET.exists():
        print(f"  ERROR: terms.parquet not found, run extraction first")
        return False

    return run_cmd(
        ["python", str(index_script)],
        f"Indexing SNOMED terms into Qdrant using {linker_model}...",
        cwd=PROJECT_ROOT,
    )


def run_text_mode(text: str, topk: int = 10, linker_model: str = DEFAULT_LINKER_MODEL):
    """Link a single text/term to SNOMED concepts."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from qdrant_client import QdrantClient
    from transformers import AutoModel, AutoTokenizer

    config = LINKER_CONFIG[linker_model]
    collection_name = config["collection"]
    model_name = config["hf_model"]

    ENT_START = "<ENT>"
    ENT_END = "</ENT>"
    FETCH_LIMIT = 5000

    print(f"\n{'='*60}")
    print(f"TEXT MODE - SNOMED Entity Linking ({linker_model.upper()})")
    print(f"{'='*60}")
    print(f"Text: {text}")
    print(f"Top-k: {topk}")
    print(f"Model: {model_name}")

    # Check Qdrant
    if not check_qdrant_running():
        print("\nERROR: Qdrant is not running!")
        print("Start Qdrant first or run the full pipeline once.")
        return

    # Check collection
    try:
        client = QdrantClient(url=QDRANT_URL, timeout=30)
        info = client.get_collection(collection_name)
        print(f"Collection: {collection_name} ({info.points_count:,} points)")
    except Exception as e:
        print(f"\nERROR: Collection '{collection_name}' not found!")
        print("Run the full pipeline first to create the index.")
        return

    # Load model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Loading model: {model_name}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()

    # Add entity markers
    special_tokens = [ENT_START, ENT_END]
    existing = set(tokenizer.get_vocab().keys())
    to_add = [t for t in special_tokens if t not in existing]
    if to_add:
        tokenizer.add_special_tokens({"additional_special_tokens": to_add})
        model.resize_token_embeddings(len(tokenizer))

    # Build query with markers
    query_text = f"{ENT_START} {text} {ENT_END}"
    print(f"Query: {query_text}")

    # Encode
    print("\nEncoding query...")
    with torch.inference_mode():
        batch = tokenizer(
            [query_text],
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt",
        ).to(device)
        out = model(**batch)
        cls_emb = out.last_hidden_state[:, 0, :]
        query_vec = F.normalize(cls_emb, p=2, dim=1).cpu().numpy().astype(np.float32)[0]

    # Search
    print("Searching...")
    results = client.query_points(
        collection_name=collection_name,
        query=query_vec.tolist(),
        limit=FETCH_LIMIT,
        with_payload=True,
    )

    # Deduplicate by concept_id (best score per concept)
    concept_best = {}
    for r in results.points:
        concept_id = r.payload.get("concept_id")
        if concept_id is None:
            continue
        if concept_id not in concept_best or r.score > concept_best[concept_id]["score"]:
            term = r.payload.get("term")
            semantic_tag = r.payload.get("semantic_tag")
            fsn = f"{term} ({semantic_tag})" if semantic_tag else term
            concept_best[concept_id] = {
                "concept_id": concept_id,
                "score": r.score,
                "term": term,
                "fsn": fsn,
                "semantic_tag": semantic_tag,
                "source": r.payload.get("source"),
            }

    sorted_results = sorted(concept_best.values(), key=lambda x: x["score"], reverse=True)[:topk]

    # Display results
    print(f"\n{'='*60}")
    print(f"TOP {len(sorted_results)} SNOMED CONCEPTS")
    print(f"{'='*60}")

    for i, r in enumerate(sorted_results, 1):
        print(f"\n{i}. {r['term']}")
        print(f"   FSN:           {r['fsn']}")
        print(f"   Concept ID:    {r['concept_id']}")
        print(f"   Semantic tag:  {r['semantic_tag']}")
        print(f"   Score:         {r['score']:.4f}")
        print(f"   Source:        {r['source']}")

    return sorted_results


def run_linking(input_path: Path, output_path: Path, topk: int, mode: str, linker_model: str) -> bool:
    """Run the linking step."""
    config = LINKER_CONFIG[linker_model]
    collection_name = config["collection"]
    linker_script = config["linker_script"]

    print_header(f"Step 3: Link Predictions to SNOMED ({linker_model})")

    if not input_path.exists():
        print(f"  ERROR: Input file not found: {input_path}")
        return False

    if not linker_script.exists():
        print(f"  ERROR: Linker script not found: {linker_script}")
        return False

    # Notes file is required for mention extraction
    if not TEST_NOTES.exists():
        print(f"  ERROR: Notes file required: {TEST_NOTES}")
        return False

    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Build command based on linker type
    if linker_model == "krissbert":
        cmd = [
            "python", str(linker_script),
            "--input", str(input_path),
            "--output", str(output_path),
            "--mode", mode,
            "--topk", str(topk),
            "--context-window", "25",
            "--collection", collection_name,
            "--notes", str(TEST_NOTES),
        ]
    else:
        # SapBERT linker uses different argument names
        cmd = [
            "python", str(linker_script),
            "--pred", str(input_path),
            "--out", str(output_path),
            "--topk-concepts", str(topk),
            "--collection", collection_name,
            "--notes", str(TEST_NOTES),
        ]

    return run_cmd(cmd, f"Linking mentions to SNOMED concepts using {linker_model}...", cwd=PROJECT_ROOT)


def main():
    parser = argparse.ArgumentParser(description="Stage 2 Pipeline Orchestrator")
    parser.add_argument(
        "--text", "-t",
        type=str,
        default=None,
        help="Link a single text/term to SNOMED (text mode)"
    )
    parser.add_argument(
        "--input", "-i",
        type=Path,
        default=STAGE1_PREDICTIONS,
        help=f"Input predictions CSV (default: {STAGE1_PREDICTIONS})"
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        default=None,
        help="Output linked CSV (default: stage2_output/{ner_model}_{linker_model}_linked.csv)"
    )
    parser.add_argument(
        "--topk", "-k",
        type=int,
        default=10,
        help="Number of candidate concepts per mention (default: 10)"
    )
    parser.add_argument(
        "--mode", "-m",
        choices=["plain", "filtered"],
        default="plain",
        help="Linking mode: plain (no type filter) or filtered (use type info)"
    )
    parser.add_argument(
        "--linker-model", "-l",
        choices=list(LINKER_CONFIG.keys()),
        default=DEFAULT_LINKER_MODEL,
        help=f"Linker model to use (default: {DEFAULT_LINKER_MODEL})"
    )
    parser.add_argument(
        "--skip-qdrant-start",
        action="store_true",
        help="Skip Qdrant startup check (assume already running)"
    )
    parser.add_argument(
        "--force-reindex",
        action="store_true",
        help="Force re-indexing even if collection exists"
    )
    args = parser.parse_args()

    linker_model = args.linker_model
    config = LINKER_CONFIG[linker_model]
    collection_name = config["collection"]

    # Text mode - link a single term
    if args.text:
        run_text_mode(args.text, args.topk, linker_model)
        return

    # Set default output path based on input filename and linker model
    if args.output is None:
        input_stem = args.input.stem
        # Extract NER model from input filename (e.g., merged_dict_gatortron -> gatortron)
        if input_stem.startswith("merged_dict_"):
            ner_model = input_stem.replace("merged_dict_", "")
        elif "_test_predictions" in input_stem:
            ner_model = input_stem.replace("_test_predictions", "")
        else:
            ner_model = input_stem
        args.output = STAGE2_OUTPUT_DIR / f"{ner_model}_{linker_model}_linked.csv"

    print("\n" + "#"*70)
    print("# STAGE 2: SNOMED ENTITY LINKING PIPELINE")
    print("#"*70)
    print(f"\nConfiguration:")
    print(f"  Input:        {args.input}")
    print(f"  Output:       {args.output}")
    print(f"  Top-k:        {args.topk}")
    print(f"  Mode:         {args.mode}")
    print(f"  Linker:       {linker_model}")
    print(f"  Collection:   {collection_name}")

    # Step 0: Check/Start Qdrant
    print_header("Step 0: Check Qdrant")

    if not args.skip_qdrant_start:
        if check_qdrant_running():
            print("  Qdrant is running")
        else:
            print("  Qdrant not running, attempting to start...")
            if not start_qdrant_docker():
                print("\n  ERROR: Could not start Qdrant.")
                print("  Please start Qdrant manually and use --skip-qdrant-start")
                print("  Example: docker run -d -p 6333:6333 -p 6334:6334 qdrant/qdrant")
                sys.exit(1)
    else:
        print("  Skipping Qdrant startup check (--skip-qdrant-start)")
        if not check_qdrant_running():
            print("  ERROR: Qdrant is not running!")
            sys.exit(1)

    # Step 1: Ensure terms.parquet exists
    if not ensure_terms_parquet():
        print("\n  ERROR: Failed to extract SNOMED terms")
        sys.exit(1)

    # Step 2: Ensure Qdrant collection exists
    if args.force_reindex:
        print("\n  Force re-indexing requested...")
        try:
            from qdrant_client import QdrantClient
            client = QdrantClient(url=QDRANT_URL, timeout=30)
            client.delete_collection(collection_name)
            print(f"  Deleted collection '{collection_name}'")
        except Exception:
            pass

    if not ensure_qdrant_collection(linker_model):
        print("\n  ERROR: Failed to create/index Qdrant collection")
        sys.exit(1)

    # Step 3: Run linking
    if not run_linking(args.input, args.output, args.topk, args.mode, linker_model):
        print("\n  ERROR: Linking failed")
        sys.exit(1)

    # Done
    print("\n" + "="*70)
    print("STAGE 2 COMPLETE")
    print("="*70)
    print(f"\nOutput: {args.output}")

    # Print summary
    if args.output.exists():
        import pandas as pd
        df = pd.read_csv(args.output)
        print(f"\nSummary:")
        print(f"  Total mentions:     {len(df):,}")
        if "score" in df.columns:
            valid_scores = df["score"].dropna()
            if len(valid_scores) > 0:
                print(f"  Linked mentions:    {len(valid_scores):,}")
                print(f"  Mean score:         {valid_scores.mean():.4f}")
                print(f"  Median score:       {valid_scores.median():.4f}")


if __name__ == "__main__":
    main()
