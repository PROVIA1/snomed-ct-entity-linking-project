#!/usr/bin/env python3
"""
Stage 1 Pipeline: Span Detection and Preprocessing.

Usage:
    # Full pipeline mode (default)
    python run_stage1_pipeline.py
    python run_stage1_pipeline.py --output path/to/output.csv

    # Text mode - extract entities from text using GLiNER only
    python run_stage1_pipeline.py --text "Patient has chest pain and fever"

    # Use HuggingFace GLiNER model (auto-downloads)
    python run_stage1_pipeline.py --text "chest pain" --model snomedproject/snomed-gliner
"""

import argparse
import subprocess
import sys
from pathlib import Path
import tempfile
import shutil
import json

# Add parent directory to path for config import
STAGE1_DIR = Path(__file__).parent
sys.path.insert(0, str(STAGE1_DIR.parent))
from config import load_config, get_physionet_paths, get_model_config

# Load configuration (validates all required data files)
config = load_config()

PROJECT_BASE = Path(__file__).parent.parent.parent.parent  # research/scripts/stage_1 -> project root

# Paths from config
physionet = get_physionet_paths(config)
TRAIN_NOTES = physionet["train_notes"]
TRAIN_ANN = physionet["train_annotations"]
TEST_NOTES = physionet["test_notes"]
TEST_ANN = physionet["test_annotations"]

OUTPUT_DIR = PROJECT_BASE / "research" / "results" / "stage1_output"
MODEL_PREDICTIONS = OUTPUT_DIR / "model_test_predictions.csv"
DICT_TEST_PREDICTIONS = OUTPUT_DIR / "dictionary_test_predictions.csv"
DICT_TRAIN_PREDICTIONS = OUTPUT_DIR / "dictionary_train_predictions.csv"


def run_cmd(cmd: list, desc: str):
    print(f"\n{'='*60}")
    print(f"{desc}")
    print(f"{'='*60}")
    result = subprocess.run(cmd, capture_output=False)
    if result.returncode != 0:
        print(f"ERROR: {desc}")
        sys.exit(1)


def generate_aho_predictions(output_path: Path, eval_notes: Path, is_train: bool = False):
    spotter = STAGE1_DIR / "ahocorasick_spotter.py"
    if not spotter.exists():
        print(f"ERROR: {spotter} not found")
        return False

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = output_path.parent / "temp_aho"

    cmd = [
        "python", str(spotter),
        "--train-notes", str(TRAIN_NOTES),
        "--train-ann", str(TRAIN_ANN),
        "--output-dir", str(temp_dir),
        "--min-length", "2",
    ]

    if is_train:
        cmd.append("--eval-on-train")
    else:
        cmd.extend(["--eval-notes", str(eval_notes)])

    print(f"Generating: {output_path.name}")
    result = subprocess.run(cmd, capture_output=False)

    if result.returncode != 0:
        return False

    for name in ["spotted_spans_train.csv", "spotted_spans_custom.csv", "spotted_spans_test.csv"]:
        src = temp_dir / name
        if src.exists():
            shutil.move(str(src), str(output_path))
            shutil.rmtree(temp_dir, ignore_errors=True)
            print(f"Saved: {output_path}")
            return True

    return False


# Model config from config.yaml
models = get_model_config(config)
GLINER_MODEL_DIR = Path(models["gliner_local"]) if models["gliner_local"] else None
ENTITY_TYPES_PATH = GLINER_MODEL_DIR / "entity_types.json" if GLINER_MODEL_DIR else None

# HuggingFace model ID
GLINER_HF_MODEL = models["gliner"]

# Default entity types
DEFAULT_ENTITY_TYPES = ["Body structure", "Clinical finding", "Procedure"]


def resolve_model(model_arg: str = None) -> str:
    """Resolve GLiNER model - supports local path or HuggingFace ID."""
    if model_arg:
        return model_arg
    if GLINER_MODEL_DIR is not None and GLINER_MODEL_DIR.exists():
        return str(GLINER_MODEL_DIR)
    return GLINER_HF_MODEL


def load_entity_types(model_id: str) -> list:
    """Load entity types from local path, HuggingFace, or use defaults."""
    # Try local path
    if model_id:
        local_path = Path(model_id)
        if local_path.exists() and (local_path / "entity_types.json").exists():
            with open(local_path / "entity_types.json") as f:
                return json.load(f)
    # Try HuggingFace
    try:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(repo_id=model_id, filename="entity_types.json")
        with open(path) as f:
            return json.load(f)
    except Exception:
        return DEFAULT_ENTITY_TYPES


def run_text_mode(text: str, threshold: float = 0.5, model: str = None):
    """Extract entities from text using GLiNER only."""
    import torch
    from gliner import GLiNER

    # Import helpers from gliner_inference
    sys.path.insert(0, str(STAGE1_DIR))
    from gliner_inference import (
        extract_mentions_from_text,
        chunk_text_char_windows,
        snap_span,
        prune_overlapping_spans,
        normalize_mention,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = resolve_model(model)

    print(f"\n{'='*60}")
    print("TEXT MODE - GLiNER Entity Extraction")
    print(f"{'='*60}")
    print(f"Device: {device}")
    print(f"Model: {model_id}")
    print(f"Threshold: {threshold}")
    print(f"Text length: {len(text)} chars")

    # Load model (works with local path or HuggingFace ID)
    print("\nLoading GLiNER model...")
    gliner = GLiNER.from_pretrained(model_id)
    gliner.eval()
    if device == "cuda":
        gliner.to("cuda")

    # Load entity types
    labels = load_entity_types(model_id)
    print(f"Entity types: {labels}")

    # Extract mentions
    print("\nExtracting entities...")
    mentions = extract_mentions_from_text(text, gliner, labels, threshold)

    # Display results
    print(f"\n{'='*60}")
    print(f"FOUND {len(mentions)} ENTITIES")
    print(f"{'='*60}")

    if mentions:
        # Group by type
        by_type = {}
        for m in mentions:
            t = m["graph_type"]
            if t not in by_type:
                by_type[t] = []
            by_type[t].append(m)

        for entity_type, items in sorted(by_type.items()):
            print(f"\n{entity_type} ({len(items)}):")
            for m in items:
                score = m.get("mention_score", 0)
                print(f"  [{m['start']:4d}-{m['end']:4d}] {m['mention']:<40} (score: {score:.3f})")

    return mentions


def run_gliner_inference(output_path: Path, notes_path: Path, model: str = None) -> bool:
    inference_script = STAGE1_DIR / "gliner_inference.py"
    if not inference_script.exists():
        print(f"ERROR: Inference script not found: {inference_script}")
        return False

    model_id = resolve_model(model)
    print(f"\nRunning GLiNER inference with model: {model_id}")

    cmd = [
        "python", str(inference_script),
        "--notes", str(notes_path),
        "--output", str(output_path),
        "--model", model_id,
    ]

    result = subprocess.run(cmd, capture_output=False)

    if result.returncode != 0:
        print("ERROR: GLiNER inference failed")
        return False

    if output_path.exists():
        print(f"Saved: {output_path}")
        return True

    return False


def main():
    parser = argparse.ArgumentParser(description="Stage 1 Pipeline")
    parser.add_argument("--output", help="Output CSV path")
    parser.add_argument("--precision_threshold", type=float, default=0.5)
    parser.add_argument("--keep_temp", action="store_true")
    parser.add_argument("--text", help="Extract entities from text (uses GLiNER only)")
    parser.add_argument("--threshold", type=float, default=0.5, help="GLiNER threshold for text mode")
    parser.add_argument(
        "--model", "-m",
        help=f"GLiNER model path or HuggingFace ID (default: {GLINER_HF_MODEL})"
    )
    args = parser.parse_args()

    # Text mode - just use GLiNER to extract entities
    if args.text:
        run_text_mode(args.text, args.threshold, args.model)
        return

    # Full pipeline mode
    print("\n" + "#"*70)
    print("# STAGE 1: SPAN DETECTION PIPELINE")
    print("#"*70)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_PREDICTIONS
    dict_test_path = DICT_TEST_PREDICTIONS
    dict_train_path = DICT_TRAIN_PREDICTIONS
    output_path = Path(args.output) if args.output else OUTPUT_DIR / "stage1_predictions.csv"

    # Step 0: Generate predictions if missing
    print("\n" + "#"*70)
    print("# STEP 0: Check/Generate Predictions")
    print("#"*70)

    if model_path.exists():
        print(f"Model predictions: {model_path}")
    else:
        print("\nModel predictions not found, generating...")
        if not run_gliner_inference(model_path, TEST_NOTES, args.model):
            print("ERROR: Could not generate model predictions")
            sys.exit(1)

    if dict_test_path.exists():
        print(f"Dictionary test: {dict_test_path}")
    else:
        print(f"\nGenerating dictionary test predictions...")
        if not generate_aho_predictions(dict_test_path, TEST_NOTES, is_train=False):
            print("ERROR: Failed to generate dictionary test predictions")
            sys.exit(1)

    if dict_train_path.exists():
        print(f"Dictionary train: {dict_train_path}")
    else:
        print(f"\nGenerating dictionary train predictions...")
        if not generate_aho_predictions(dict_train_path, TRAIN_NOTES, is_train=True):
            print("ERROR: Failed to generate dictionary train predictions")
            sys.exit(1)

    temp_dir = Path(tempfile.mkdtemp(prefix="stage1_"))
    print(f"\nTemp dir: {temp_dir}")

    try:
        # Step 1: Preprocess Model Predictions
        print("\n" + "#"*70)
        print("# STEP 1: Preprocess Model Predictions")
        print("#"*70)

        model_cleaned = temp_dir / "model_cleaned.csv"

        run_cmd([
            "python", str(STAGE1_DIR / "preprocess.py"),
            "--pred", str(model_path),
            "--notes", str(TEST_NOTES),
            "--out_kept", str(model_cleaned),
            "--out_dropped", str(temp_dir / "model_dropped.csv"),
            "--gold", str(TEST_ANN),
        ], "Preprocess model predictions")

        # Step 2: Preprocess Dictionary Test
        print("\n" + "#"*70)
        print("# STEP 2: Preprocess Dictionary Test")
        print("#"*70)

        dict_cleaned = temp_dir / "dict_cleaned.csv"

        run_cmd([
            "python", str(STAGE1_DIR / "preprocess.py"),
            "--pred", str(dict_test_path),
            "--notes", str(TEST_NOTES),
            "--out_kept", str(dict_cleaned),
            "--out_dropped", str(temp_dir / "dict_dropped.csv"),
            "--gold", str(TEST_ANN),
        ], "Preprocess dictionary test")

        # Step 3: Filter Dictionary by Training Precision
        print("\n" + "#"*70)
        print(f"# STEP 3: Filter Dictionary (threshold={args.precision_threshold})")
        print("#"*70)

        train_cleaned = temp_dir / "train_cleaned.csv"

        run_cmd([
            "python", str(STAGE1_DIR / "preprocess.py"),
            "--pred", str(dict_train_path),
            "--notes", str(TRAIN_NOTES),
            "--out_kept", str(train_cleaned),
            "--out_dropped", str(temp_dir / "train_dropped.csv"),
            "--gold", str(TRAIN_ANN),
        ], "Preprocess dictionary train")

        dict_filtered = temp_dir / "dict_filtered.csv"

        run_cmd([
            "python", str(STAGE1_DIR / "generate_blacklist.py"),
            "--train_pred", str(train_cleaned),
            "--train_gold", str(TRAIN_ANN),
            "--test_pred", str(dict_cleaned),
            "--out", str(dict_filtered),
            "--precision_threshold", str(args.precision_threshold),
        ], f"Filter by precision ({args.precision_threshold})")

        # Step 4: Merge and Dedup
        print("\n" + "#"*70)
        print("# STEP 4: Merge and Dedup")
        print("#"*70)

        run_cmd([
            "python", str(STAGE1_DIR / "merge.py"),
            "--inputs", str(model_cleaned), str(dict_filtered),
            "--output", str(output_path),
        ], "Merge and dedup")

        print("\n" + "="*70)
        print("STAGE 1 COMPLETE")
        print("="*70)
        print(f"Output: {output_path}")

    finally:
        if not args.keep_temp:
            shutil.rmtree(temp_dir, ignore_errors=True)
        else:
            print(f"\nTemp files: {temp_dir}")


if __name__ == "__main__":
    main()
