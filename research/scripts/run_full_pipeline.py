#!/usr/bin/env python3
"""
Full Pipeline: Span Detection + SNOMED Entity Linking + Optional Verification.

This script orchestrates the complete entity linking pipeline:
- Stage 1: Span detection (GatorTron/GLiNER/BioClinicalBERT + dictionary spotter)
- Stage 2: SNOMED concept linking (KRISSBERT/SapBERT + Qdrant)
- Stage 3: LLM-based concept verification (optional, via --verify flag)

Usage:
    # Full pipeline on test set (default: gatortron + krissbert)
    python research/scripts/run_full_pipeline.py

    # Choose NER model for Stage 1 (gliner, gatortron, bioclinicalbert)
    python research/scripts/run_full_pipeline.py --ner-model gliner
    python research/scripts/run_full_pipeline.py --ner-model gatortron
    python research/scripts/run_full_pipeline.py --ner-model bioclinicalbert

    # Choose linker model for Stage 2 (krissbert or sapbert)
    python research/scripts/run_full_pipeline.py --linker-model krissbert
    python research/scripts/run_full_pipeline.py --linker-model sapbert

    # Combine both options
    python research/scripts/run_full_pipeline.py --ner-model gliner --linker-model sapbert
    python research/scripts/run_full_pipeline.py --ner-model gatortron --linker-model krissbert

    # With Stage 3 verification (LLM-based)
    python research/scripts/run_full_pipeline.py --verify --verify-backend openai
    python research/scripts/run_full_pipeline.py --verify --verify-backend ollama --verify-model qwen2.5:32b-instruct-q4_K_M

    # Text mode - extract entities and link to SNOMED (uses GLiNER for extraction)
    python research/scripts/run_full_pipeline.py --text "Patient has chest pain and fever"
    python research/scripts/run_full_pipeline.py --text "chest pain" --linker-model sapbert

    # Text mode with Stage 3 verification
    python research/scripts/run_full_pipeline.py --text "Patient has chest pain and fever" --verify --verify-backend ollama

    # Custom input/output
    python research/scripts/run_full_pipeline.py --output path/to/output.csv

    # Setup prerequisites (Qdrant, index, etc.)
    python research/scripts/run_full_pipeline.py --setup
    python research/scripts/run_full_pipeline.py --setup --linker-model sapbert

    # Skip Stage 1 (use existing predictions)
    python research/scripts/run_full_pipeline.py --skip-stage1 --linker-model krissbert

Prerequisites:
    1. Qdrant running (docker run -d -p 6333:6333 qdrant/qdrant)
    2. SNOMED RF2, PhysioNet, and Athena data files present
    3. NER model (GatorTron/GLiNER/BioClinicalBERT - auto-downloads from HuggingFace)
    4. Linker model (KRISSBERT/SapBERT - auto-downloads from HuggingFace)
    5. All data paths configured in research/config.yaml
   

"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

# Add scripts directory to path for config import
SCRIPTS_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPTS_DIR))
from config import (
    load_config,
    get_terms_parquet_path,
    get_model_config,
    get_infrastructure_config,
)
from typing import Optional

# For optional evaluation report generation
try:
    from research.scripts.evaluation.report_utils import (
        load_concept_names as _load_concept_names,
        generate_html_report as _generate_html_report,
    )
except Exception:
    _load_concept_names = None
    _generate_html_report = None

# Load configuration (validates all required data files)
config = load_config()

# Path configuration
PROJECT_ROOT = SCRIPTS_DIR.parent.parent  # research/scripts -> project root

# Stage scripts
STAGE1_SCRIPT = SCRIPTS_DIR / "stage_1" / "run_stage1_pipeline.py"
STAGE2_SCRIPT = SCRIPTS_DIR / "stage_2" / "run_stage2_pipeline.py"
STAGE3_SCRIPT = SCRIPTS_DIR / "concept_id_verification_agent" / "run_verification.py"
STAGE2_DIR = SCRIPTS_DIR / "stage_2"
EXTRACT_TERMS_SCRIPT = STAGE2_DIR / "extract_snomed_terms.py"

# Output paths
STAGE1_OUTPUT = PROJECT_ROOT / "research" / "results" / "stage1_output" / "stage1_predictions.csv"
STAGE2_OUTPUT = PROJECT_ROOT / "research" / "results" / "stage2_output" / "linked_predictions.csv"
STAGE3_OUTPUT = PROJECT_ROOT / "research" / "results" / "stage3_output" / "verified_predictions.csv"
TERMS_PARQUET = PROJECT_ROOT / "research" / "data" / "snomedgraph" / "terms.parquet"
MODELS_DIR = PROJECT_ROOT / "research" / "models"

# Stage 1 NER model configurations
NER_MODEL_CONFIG = {
    "gliner": {
        "local_path": MODELS_DIR / "gliner" / "final_model",
        "hf_model": "snomedproject/snomed-gliner",
    },
    "gatortron": {
        "local_path": MODELS_DIR / "gatortron_lora" / "final_model",
        "hf_model": "snomedproject/gatortron-large_lora",
    },
    "bioclinicalbert": {
        "local_path": MODELS_DIR / "bioclinicalbert",
        "hf_model": None,
    },
}
DEFAULT_NER_MODEL = "gatortron"
DEFAULT_ENTITY_TYPES = ["Body structure", "Clinical finding", "Procedure"]

# GLiNER specific (for text mode which uses GLiNER)
GLINER_MODEL_DIR = NER_MODEL_CONFIG["gliner"]["local_path"]
GLINER_HF_MODEL = NER_MODEL_CONFIG["gliner"]["hf_model"]

# Qdrant config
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


def resolve_gliner_model(model_arg: str = None) -> str:
    """Resolve GLiNER model - supports local path or HuggingFace ID."""
    if model_arg:
        return model_arg
    if GLINER_MODEL_DIR is not None and GLINER_MODEL_DIR.exists():
        return str(GLINER_MODEL_DIR)
    return GLINER_HF_MODEL


def load_entity_types(model_id: str) -> list:
    """Load entity types from local path, HuggingFace, or use defaults."""
    import json
    local_path = Path(model_id)
    if local_path.exists() and (local_path / "entity_types.json").exists():
        with open(local_path / "entity_types.json") as f:
            return json.load(f)
    try:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(repo_id=model_id, filename="entity_types.json")
        with open(path) as f:
            return json.load(f)
    except Exception:
        return DEFAULT_ENTITY_TYPES


def print_header(text: str):
    """Print a section header."""
    print(f"\n{'#'*70}")
    print(f"# {text}")
    print(f"{'#'*70}")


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
    """Check if Qdrant is running."""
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

    result = subprocess.run(["docker", "--version"], capture_output=True)
    if result.returncode != 0:
        print("  ERROR: Docker not found.")
        return False

    # Check if container exists
    result = subprocess.run(
        ["docker", "ps", "-a", "--filter", "name=qdrant", "--format", "{{.Names}}"],
        capture_output=True, text=True,
    )

    if "qdrant" in result.stdout:
        print("  Starting existing qdrant container...")
        subprocess.run(["docker", "start", "qdrant"], capture_output=True)
    else:
        print("  Creating new qdrant container...")
        cmd = [
            "docker", "run", "-d",
            "--name", "qdrant",
            "-p", "6333:6333", "-p", "6334:6334",
            "-v", f"{PROJECT_ROOT / 'qdrant_storage'}:/qdrant/storage",
            "qdrant/qdrant"
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"  ERROR: {result.stderr}")
            return False

    # Wait for ready
    print("  Waiting for Qdrant...")
    for i in range(30):
        time.sleep(1)
        if check_qdrant_running():
            print("  Qdrant is ready!")
            return True
    return False


def check_collection_exists(linker_model: str = DEFAULT_LINKER_MODEL) -> bool:
    """Check if Qdrant collection exists with data."""
    collection_name = LINKER_CONFIG[linker_model]["collection"]
    try:
        from qdrant_client import QdrantClient
        client = QdrantClient(url=QDRANT_URL, timeout=30)
        info = client.get_collection(collection_name)
        return info.points_count > 0
    except Exception:
        return False


def setup_prerequisites(auto_start_qdrant: bool = True, linker_model: str = DEFAULT_LINKER_MODEL) -> bool:
    """
    Set up all prerequisites for the pipeline.
    Returns True if successful, False otherwise.
    """
    config = LINKER_CONFIG[linker_model]
    collection_name = config["collection"]
    index_script = config["index_script"]

    print_header(f"SETUP: Checking Prerequisites ({linker_model})")

    # 1. Check Qdrant
    print("\n[1/3] Checking Qdrant...")
    if check_qdrant_running():
        print("  Qdrant is running")
    elif auto_start_qdrant:
        if not start_qdrant_docker():
            print("\n  ERROR: Could not start Qdrant.")
            print("  Please start manually: docker run -d -p 6333:6333 -p 6334:6334 qdrant/qdrant")
            return False
    else:
        print("  ERROR: Qdrant is not running!")
        print("  Start with: docker run -d -p 6333:6333 -p 6334:6334 qdrant/qdrant")
        return False

    # 2. Check/extract terms.parquet
    print("\n[2/3] Checking SNOMED terms...")
    if TERMS_PARQUET.exists():
        import pandas as pd
        df = pd.read_parquet(TERMS_PARQUET)
        print(f"  terms.parquet exists ({len(df):,} terms)")
    else:
        print("  terms.parquet not found, extracting...")
        if not EXTRACT_TERMS_SCRIPT.exists():
            print(f"  ERROR: Script not found: {EXTRACT_TERMS_SCRIPT}")
            return False
        if not run_cmd(["python", str(EXTRACT_TERMS_SCRIPT)], "  Extracting SNOMED terms...", cwd=PROJECT_ROOT):
            return False

    # 3. Check/create Qdrant collection
    print(f"\n[3/3] Checking Qdrant collection ({linker_model})...")
    if check_collection_exists(linker_model):
        from qdrant_client import QdrantClient
        client = QdrantClient(url=QDRANT_URL, timeout=30)
        info = client.get_collection(collection_name)
        print(f"  Collection '{collection_name}' exists ({info.points_count:,} points)")
    else:
        print(f"  Collection '{collection_name}' not found, indexing...")
        if not index_script.exists():
            print(f"  ERROR: Script not found: {index_script}")
            return False
        if not run_cmd(["python", str(index_script)], f"  Indexing SNOMED terms using {linker_model}...", cwd=PROJECT_ROOT):
            return False

    print("\n" + "="*70)
    print("  SETUP COMPLETE - All prerequisites ready!")
    print("="*70)
    return True


def check_prerequisites_quick(gliner_model: str = None, linker_model: str = DEFAULT_LINKER_MODEL) -> tuple[bool, list[str]]:
    """Quick check of prerequisites. Returns (all_ok, list of missing items)."""
    collection_name = LINKER_CONFIG[linker_model]["collection"]
    missing = []

    if not check_qdrant_running():
        missing.append("Qdrant not running")

    if not TERMS_PARQUET.exists():
        missing.append("terms.parquet not found")

    if not check_collection_exists(linker_model):
        missing.append(f"Qdrant collection '{collection_name}' not found")

    # GLiNER: check local path only if configured and using local model
    model_id = resolve_gliner_model(gliner_model)
    if GLINER_MODEL_DIR is not None and model_id == str(GLINER_MODEL_DIR) and not GLINER_MODEL_DIR.exists():
        missing.append(f"GLiNER model not found at {GLINER_MODEL_DIR}")
    # If using HuggingFace ID, assume it's available (will download on use)

    return len(missing) == 0, missing


def run_text_mode(text: str, topk: int = 10, auto_setup: bool = True, gliner_model: str = None, linker_model: str = DEFAULT_LINKER_MODEL,
                  verify: bool = False, verify_backend: str = "ollama", verify_model: str = None):
    """
    Text mode: Extract entities from text and link to SNOMED.
    Combines GLiNER extraction (stage 1) with linker model linking (stage 2).
    """
    import torch
    import numpy as np
    import pandas as pd
    import torch.nn.functional as F
    from qdrant_client import QdrantClient
    from transformers import AutoModel, AutoTokenizer

    # Get linker config
    linker_config = LINKER_CONFIG[linker_model]
    collection_name = linker_config["collection"]
    hf_model = linker_config["hf_model"]

    ENT_START = "<ENT>"
    ENT_END = "</ENT>"
    FETCH_LIMIT = 5000
    FSN_TYPE_ID = "900000000000003001"

    # Resolve GLiNER model (local path or HuggingFace ID)
    model_id = resolve_gliner_model(gliner_model)

    print_header(f"FULL PIPELINE - TEXT MODE ({linker_model.upper()})")
    print(f"\nInput text: {text}")
    print(f"Top-k per entity: {topk}")
    print(f"GLiNER model: {model_id}")
    print(f"Linker model: {hf_model}")

    # ─────────────────────────────────────────────────────────────────────
    # Check Prerequisites
    # ─────────────────────────────────────────────────────────────────────
    all_ok, missing = check_prerequisites_quick(gliner_model, linker_model)
    if not all_ok:
        print("\nMissing prerequisites:")
        for m in missing:
            print(f"  - {m}")

        # Check if GLiNER is the issue (can't auto-setup)
        gliner_missing = any("GLiNER" in m for m in missing)

        if auto_setup and not gliner_missing:
            print("\nAttempting automatic setup...")
            if not setup_prerequisites(linker_model=linker_model):
                print("\nSetup failed. Please check the errors above.")
                return
        elif gliner_missing:
            print("\nGLiNER model must be trained or downloaded separately.")
            print(f"Or use: --model {GLINER_HF_MODEL}")
            return
        else:
            print("\nRun setup first:")
            print("  python research/scripts/run_full_pipeline.py --setup")
            return

    # ─────────────────────────────────────────────────────────────────────
    # Load FSN lookup for displaying Full Specified Names
    # ─────────────────────────────────────────────────────────────────────
    fsn_lookup = {}
    # Load FSN from RF2 file (terms.parquet has stripped semantic tags)
    RF2_DESC_PATH = PROJECT_ROOT / "research" / "data" / "snomedgraph" / \
        "SnomedCT_InternationalRF2_PRODUCTION_20251101T120000Z" / \
        "Snapshot" / "Terminology" / "sct2_Description_Snapshot-en_INT_20251101.txt"

    if RF2_DESC_PATH.exists():
        print("\nLoading FSN lookup from RF2...")
        desc_df = pd.read_csv(RF2_DESC_PATH, sep="\t", dtype=str, usecols=["conceptId", "term", "typeId", "active"])
        fsn_df = desc_df[(desc_df["active"] == "1") & (desc_df["typeId"] == FSN_TYPE_ID)]
        fsn_lookup = dict(zip(fsn_df["conceptId"], fsn_df["term"]))
        print(f"  Loaded {len(fsn_lookup):,} FSNs")

    # ─────────────────────────────────────────────────────────────────────
    # Stage 1: Entity Extraction with GLiNER
    # ─────────────────────────────────────────────────────────────────────
    print_header("STAGE 1: Entity Extraction (GLiNER)")

    # Import GLiNER
    from gliner import GLiNER

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"Device: {device}")
    print(f"Loading GLiNER model: {model_id}")

    # Load model (works with local path or HuggingFace ID)
    gliner = GLiNER.from_pretrained(model_id)
    gliner.eval()
    if device == "cuda":
        gliner.to("cuda")

    # Load entity types
    labels = load_entity_types(model_id)
    print(f"Entity types: {labels}")

    # Extract entities
    print("\nExtracting entities...")
    entities = gliner.predict_entities(text, labels, threshold=0.5)

    if not entities:
        print("\nNo entities found in the text.")
        return

    print(f"\nFound {len(entities)} entities:")
    for i, ent in enumerate(entities, 1):
        print(f"  {i}. [{ent['start']:3d}-{ent['end']:3d}] {ent['text']:<30} ({ent['label']})")

    # ─────────────────────────────────────────────────────────────────────
    # Stage 2: SNOMED Linking
    # ─────────────────────────────────────────────────────────────────────
    print_header(f"STAGE 2: SNOMED Linking ({linker_model.upper()})")

    client = QdrantClient(url=QDRANT_URL, timeout=30)
    info = client.get_collection(collection_name)
    print(f"Collection: {collection_name} ({info.points_count:,} points)")

    # Load linker model
    print(f"Loading {linker_model} model: {hf_model}")
    tokenizer = AutoTokenizer.from_pretrained(hf_model)
    model = AutoModel.from_pretrained(hf_model).to(device).eval()

    # Add entity markers
    special_tokens = [ENT_START, ENT_END]
    existing = set(tokenizer.get_vocab().keys())
    to_add = [t for t in special_tokens if t not in existing]
    if to_add:
        tokenizer.add_special_tokens({"additional_special_tokens": to_add})
        model.resize_token_embeddings(len(tokenizer))

    # Link each entity
    print(f"\nLinking entities to SNOMED...")
    results = []

    for ent in entities:
        mention = ent["text"]
        ent_type = ent["label"]
        start, end = ent["start"], ent["end"]

        # Build query with context
        left_ctx = text[:start].split()[-10:]  # 10 words left context
        right_ctx = text[end:].split()[:10]    # 10 words right context
        query_text = " ".join(left_ctx) + f" {ENT_START} {mention} {ENT_END} " + " ".join(right_ctx)

        # Encode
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
        search_results = client.query_points(
            collection_name=collection_name,
            query=query_vec.tolist(),
            limit=FETCH_LIMIT,
            with_payload=True,
        )

        # Deduplicate by concept_id
        concept_best = {}
        for r in search_results.points:
            concept_id = r.payload.get("concept_id")
            if concept_id is None:
                continue
            if concept_id not in concept_best or r.score > concept_best[concept_id]["score"]:
                term = r.payload.get("term")
                semantic_tag = r.payload.get("semantic_tag")
                # Get actual FSN from lookup, fallback to constructed one
                actual_fsn = fsn_lookup.get(concept_id)
                if not actual_fsn:
                    actual_fsn = f"{term} ({semantic_tag})" if semantic_tag else term
                concept_best[concept_id] = {
                    "concept_id": concept_id,
                    "score": r.score,
                    "term": term,
                    "fsn": actual_fsn,
                    "semantic_tag": semantic_tag,
                }

        sorted_concepts = sorted(concept_best.values(), key=lambda x: x["score"], reverse=True)[:topk]

        results.append({
            "mention": mention,
            "type": ent_type,
            "start": start,
            "end": end,
            "candidates": sorted_concepts,
        })

    # ─────────────────────────────────────────────────────────────────────
    # Display Results
    # ─────────────────────────────────────────────────────────────────────
    print_header("RESULTS")

    for res in results:
        print(f"\n{'─'*60}")
        print(f"Mention: \"{res['mention']}\" ({res['type']})")
        print(f"Position: [{res['start']}-{res['end']}]")
        print(f"Top {len(res['candidates'])} SNOMED candidates:")

        for i, c in enumerate(res['candidates'], 1):
            print(f"  {i}. {c['fsn']}")
            print(f"     Matched term: {c['term']}")
            print(f"     ID: {c['concept_id']} | Score: {c['score']:.4f}")

    # ─────────────────────────────────────────────────────────────────────
    # Stage 3: Verification (optional)
    # ─────────────────────────────────────────────────────────────────────
    if verify and results:
        print_header("STAGE 3: LLM-based Concept Verification")
        print(f"Backend: {verify_backend}")
        print(f"Model: {verify_model or ('default for ' + verify_backend)}")

        from concept_id_verification_agent import VerificationAgent, VerificationInput

        agent = VerificationAgent(model=verify_model, backend=verify_backend)

        # Inject note text so context tools work
        agent.tool_handlers.notes["text_mode"] = text

        import asyncio

        for res in results:
            print(f"\n{'─'*60}")
            print(f"Verifying: \"{res['mention']}\"")

            input_data = VerificationInput(
                mention=res["mention"],
                candidates=res["candidates"],
                note_id="text_mode",
                note_text=text,
                start=res["start"],
                end=res["end"],
                entity_type=res.get("type"),
            )

            result = asyncio.run(agent.verify(input_data))

            print(f"  Status: {result.status}")
            print(f"  Verified: {result.verified_concept_id} - {result.verified_fsn}")
            print(f"  Confidence: {result.confidence}")
            print(f"  Reasoning: {result.reasoning}")
            print(f"  Tools called: {result.tools_called}")

            # Check if concept changed
            original_id = res["candidates"][0]["concept_id"] if res["candidates"] else None
            if result.verified_concept_id and result.verified_concept_id != original_id:
                print(f"  ** CHANGED from {original_id} **")

    return results


def main():
    parser = argparse.ArgumentParser(description="Full Entity Linking Pipeline")
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="Extract entities from text and link to SNOMED (text mode)"
    )
    parser.add_argument(
        "--setup",
        action="store_true",
        help="Set up prerequisites (Qdrant, index, etc.)"
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        default=None,
        help=f"Output CSV path (default: {STAGE2_OUTPUT})"
    )
    parser.add_argument(
        "--topk", "-k",
        type=int,
        default=10,
        help="Number of candidate concepts per mention (default: 10)"
    )
    parser.add_argument(
        "--skip-stage1",
        action="store_true",
        help="Skip stage 1 (use existing stage 1 predictions)"
    )
    parser.add_argument(
        "--mode",
        choices=["plain", "filtered"],
        default="plain",
        help="Linking mode: plain or filtered (default: plain)"
    )
    parser.add_argument(
        "--gliner-model",
        type=str,
        default=None,
        help=f"GLiNER model path or HuggingFace ID (default: {GLINER_HF_MODEL})"
    )
    parser.add_argument(
        "--linker-model", "-l",
        choices=list(LINKER_CONFIG.keys()),
        default=DEFAULT_LINKER_MODEL,
        help=f"Linker model to use for Stage 2 (default: {DEFAULT_LINKER_MODEL})"
    )
    parser.add_argument(
        "--ner-model", "-n",
        choices=list(NER_MODEL_CONFIG.keys()),
        default=DEFAULT_NER_MODEL,
        help=f"NER model to use for Stage 1 (default: {DEFAULT_NER_MODEL})"
    )
    # Stage 3 verification options
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run Stage 3: LLM-based concept verification after linking"
    )
    parser.add_argument(
        "--verify-backend",
        type=str,
        default="ollama",
        choices=["ollama", "anthropic", "nvidia", "openai"],
        help="LLM backend for Stage 3 verification (default: ollama)"
    )
    parser.add_argument(
        "--verify-model",
        type=str,
        default=None,
        help="Model for Stage 3 verification (default: backend-specific default)"
    )
    parser.add_argument(
        "--verify-concurrency",
        type=int,
        default=5,
        help="Max concurrent API calls for Stage 3 (default: 5)"
    )
    # Evaluation report options
    parser.add_argument(
        "--eval-report",
        action="store_true",
        help="Generate evaluation HTML report after Stage 2 (default: off)",
    )
    parser.add_argument(
        "--eval-dataset",
        choices=["test", "train"],
        default="test",
        help="Dataset to evaluate against when generating report (default: test)",
    )
    parser.add_argument(
        "--eval-output",
        type=Path,
        default=PROJECT_ROOT / "research" / "results" / "eval_report.html",
        help="Evaluation report output HTML path",
    )
    args = parser.parse_args()

    linker_model = args.linker_model
    ner_model = args.ner_model

    # Setup mode
    if args.setup:
        setup_prerequisites(linker_model=linker_model)
        return

    # Text mode
    if args.text:
        run_text_mode(
            args.text, args.topk,
            gliner_model=args.gliner_model,
            linker_model=linker_model,
            verify=args.verify,
            verify_backend=args.verify_backend,
            verify_model=args.verify_model,
        )
        return

    # Full pipeline mode
    output_path = args.output or STAGE2_OUTPUT

    print("\n" + "="*70)
    print("  FULL ENTITY LINKING PIPELINE")
    print(f"  Stage 1: Span Detection ({ner_model.upper()} + Dictionary)")
    print(f"  Stage 2: SNOMED Linking ({linker_model.upper()} + Qdrant)")
    if args.verify:
        print(f"  Stage 3: Verification ({args.verify_backend.upper()})")
    print("="*70)

    # Stage 1: Span Detection
    if not args.skip_stage1:
        print_header(f"STAGE 1: Span Detection ({ner_model.upper()})")

        if not STAGE1_SCRIPT.exists():
            print(f"ERROR: Stage 1 script not found: {STAGE1_SCRIPT}")
            sys.exit(1)

        stage1_cmd = ["python", str(STAGE1_SCRIPT), "--ner-model", ner_model]
        if args.gliner_model:
            stage1_cmd.extend(["--model", args.gliner_model])

        if not run_cmd(stage1_cmd, f"Running stage 1 pipeline with {ner_model}..."):
            print("\nERROR: Stage 1 failed")
            sys.exit(1)
    else:
        print_header("STAGE 1: Skipped (using existing predictions)")
        if not STAGE1_OUTPUT.exists():
            print(f"ERROR: Stage 1 predictions not found: {STAGE1_OUTPUT}")
            sys.exit(1)
        print(f"Using: {STAGE1_OUTPUT}")

    # Stage 2: SNOMED Linking
    print_header(f"STAGE 2: SNOMED Linking ({linker_model.upper()})")

    if not STAGE2_SCRIPT.exists():
        print(f"ERROR: Stage 2 script not found: {STAGE2_SCRIPT}")
        sys.exit(1)

    stage2_cmd = [
        "python", str(STAGE2_SCRIPT),
        "--input", str(STAGE1_OUTPUT),
        "--output", str(output_path),
        "--topk", str(args.topk),
        "--mode", args.mode,
        "--linker-model", linker_model,
        "--skip-qdrant-start",
    ]

    if not run_cmd(stage2_cmd, f"Running stage 2 pipeline with {linker_model}..."):
        print("\nERROR: Stage 2 failed")
        sys.exit(1)

    # Stage 3: Verification (optional)
    if args.verify:
        print_header("STAGE 3: LLM-based Concept Verification")

        if not STAGE3_SCRIPT.exists():
            print(f"ERROR: Stage 3 script not found: {STAGE3_SCRIPT}")
            sys.exit(1)

        stage3_output = STAGE3_OUTPUT
        stage3_cmd = [
            "python", str(STAGE3_SCRIPT),
            "--input", str(output_path),
            "--output", str(stage3_output),
            "--backend", args.verify_backend,
            "--concurrency", str(args.verify_concurrency),
        ]
        if args.verify_model:
            stage3_cmd.extend(["--model", args.verify_model])

        if not run_cmd(stage3_cmd, f"Running stage 3 verification with {args.verify_backend}..."):
            print("\nERROR: Stage 3 failed")
            sys.exit(1)

        output_path = stage3_output

    # Done
    print("\n" + "="*70)
    print("  PIPELINE COMPLETE")
    print("="*70)
    print(f"\nOutput: {output_path}")

    # Optional: Evaluation report
    if args.eval_report:
        print_header("EVALUATION REPORT")
        if _load_concept_names is None or _generate_html_report is None:
            print("Evaluation utilities not available. Skipping report generation.")
            return

        try:
            ds = args.eval_dataset
            notes_path = Path(config["data"]["physionet"][f"{ds}_notes"]).resolve()
            gt_path = Path(config["data"]["physionet"][f"{ds}_annotations"]).resolve()
            terms_path = get_terms_parquet_path(config)

            if not notes_path.exists() or not gt_path.exists():
                print("One or more evaluation inputs not found. Skipping report.")
                print(f"  Notes: {notes_path}")
                print(f"  Ground truth: {gt_path}")
                return

            import pandas as pd
            pred_df = pd.read_csv(output_path)
            gt_df = pd.read_csv(gt_path)
            notes_df = pd.read_csv(notes_path)

            # Filter GT to notes present in predictions
            pred_note_ids = set(pred_df["note_id"].astype(str).unique())
            gt_df = gt_df[gt_df["note_id"].astype(str).isin(pred_note_ids)]

            concept_names = {}
            if terms_path.exists():
                concept_names = _load_concept_names(str(terms_path))

            report_path = _generate_html_report(
                pred_df=pred_df,
                gt_df=gt_df,
                notes_df=notes_df,
                metrics={},
                output_path=args.eval_output,
                title=f"SNOMED CT Entity Linking Evaluation Report ({ds})",
                concept_names=concept_names,
            )
            print(f"Evaluation report saved to: {report_path}")
        except Exception as e:
            print(f"Failed to generate evaluation report: {e}")


if __name__ == "__main__":
    main()


# python research/scripts/run_full_pipeline.py --text "Patient has chest pain and fever, heartache and muscle pain"
