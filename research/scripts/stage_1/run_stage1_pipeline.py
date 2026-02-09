#!/usr/bin/env python3
"""
Stage 1 Pipeline: Span Detection and Preprocessing.

Usage:
    # Full pipeline mode with default model (GatorTron)
    python run_stage1_pipeline.py
    python run_stage1_pipeline.py --output path/to/output.csv

    # Choose NER model: gliner, gatortron, or bioclinicalbert
    python run_stage1_pipeline.py --ner-model gliner
    python run_stage1_pipeline.py --ner-model bioclinicalbert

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

STAGE1_DIR = Path(__file__).parent
PROJECT_BASE = Path(__file__).parent.parent.parent.parent  # research/scripts/stage_1 -> project root

DATA_DIR = PROJECT_BASE / "research" / "data"
TRAIN_NOTES = DATA_DIR / "mimic-iv_notes_training_set.csv"
TRAIN_ANN_CLEANED = DATA_DIR / "train_annotations_cleaned.csv"
TEST_NOTES = DATA_DIR / "mimic-iv_notes_test_set.csv"
TEST_ANN_CLEANED = DATA_DIR / "test_annotations_cleaned.csv"

OUTPUT_DIR = PROJECT_BASE / "research" / "results" / "stage1_output"
DICT_TEST_PREDICTIONS = OUTPUT_DIR / "dictionary_test_predictions.csv"
DICT_TRAIN_PREDICTIONS = OUTPUT_DIR / "dictionary_train_predictions.csv"


def ensure_cleaned_annotations():
    """Run clean_annotations.py if cleaned annotation files don't exist."""
    if TRAIN_ANN_CLEANED.exists() and TEST_ANN_CLEANED.exists():
        print("Cleaned annotations already exist.")
        return True

    if not TRAIN_ANN_CLEANED.exists():
        print(f"Missing: {TRAIN_ANN_CLEANED}")
    if not TEST_ANN_CLEANED.exists():
        print(f"Missing: {TEST_ANN_CLEANED}")

    clean_script = STAGE1_DIR / "clean_annotations.py"
    if not clean_script.exists():
        print(f"ERROR: {clean_script} not found")
        return False

    print("\nRunning clean_annotations.py...")
    result = subprocess.run(["python", str(clean_script)], capture_output=False)

    if result.returncode != 0:
        print("ERROR: Failed to clean annotations")
        return False

    return True


def run_cmd(cmd: list, desc: str):
    print(f"\n{'='*60}")
    print(f"{desc}")
    print(f"{'='*60}")
    result = subprocess.run(cmd, capture_output=False)
    if result.returncode != 0:
        print(f"ERROR: {desc}")
        sys.exit(1)


def generate_aho_predictions(output_path: Path, eval_notes: Path, is_train: bool = False):
    spotter = STAGE1_DIR / "Rule_based" / "ahocorasick_spotter.py"
    if not spotter.exists():
        print(f"ERROR: {spotter} not found")
        return False

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = output_path.parent / "temp_aho"

    cmd = [
        "python", str(spotter),
        "--train-notes", str(TRAIN_NOTES),
        "--train-ann", str(TRAIN_ANN_CLEANED),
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


# Model configurations
MODELS_DIR = PROJECT_BASE / "research" / "models"

MODEL_CONFIG = {
    "gliner": {
        "local_path": MODELS_DIR / "gliner" / "final_model",
        "hf_model": "snomedproject/snomed-gliner",
        "inference_script": STAGE1_DIR / "Gliner" / "gliner_inference.py",
        "trainer_script": STAGE1_DIR / "Gliner" / "gliner_trainer.py",
    },
    "gatortron": {
        "local_path": MODELS_DIR / "gatortron_lora" / "final_model",
        "hf_model": "snomedproject/gatortron-large_lora",
        "inference_script": STAGE1_DIR / "gatortron_lora" / "gatortron_inference.py",
        "trainer_script": STAGE1_DIR / "gatortron_lora" / "gatortron_trainer.py",
    },
    "bioclinicalbert": {
        "local_path": MODELS_DIR / "bioclinicalbert",
        "hf_model": None,
        "inference_script": STAGE1_DIR / "bioclinicalbert" / "bioclinicalbert_inference.py",
        "trainer_script": STAGE1_DIR / "bioclinicalbert" / "bioclinicalbert_trainer.py",
    },
}

DEFAULT_NER_MODEL = "gatortron"
DEFAULT_ENTITY_TYPES = ["Body structure", "Clinical finding", "Procedure"]


def check_hf_model_available(hf_model: str) -> bool:
    """Check if HuggingFace model is accessible."""
    if not hf_model:
        return False
    try:
        from huggingface_hub import list_repo_files
        list_repo_files(hf_model, token=True)
        return True
    except Exception:
        return False


def ensure_preprocess_data() -> bool:
    """Ensure SNOMED concept mappings exist for training."""
    preprocess_dir = DATA_DIR / "preprocess_data"
    required_files = ["proc_sctid_syn.json", "find_sctid_syn.json", "body_sctid_syn.json"]

    missing = [f for f in required_files if not (preprocess_dir / f).exists()]

    if not missing:
        print("SNOMED concept mappings already exist.")
        return True

    print(f"\nMissing SNOMED concept mappings: {missing}")
    print("Running data.py to generate them...")

    data_script = STAGE1_DIR / "data.py"
    if not data_script.exists():
        print(f"ERROR: {data_script} not found")
        return False

    result = subprocess.run(["python", str(data_script)], capture_output=False)

    if result.returncode != 0:
        print("ERROR: Failed to generate SNOMED concept mappings")
        return False

    # Verify files were created
    still_missing = [f for f in required_files if not (preprocess_dir / f).exists()]
    if still_missing:
        print(f"ERROR: Still missing files: {still_missing}")
        return False

    return True


def run_training(ner_model: str) -> bool:
    """Run training for the specified model."""
    config = MODEL_CONFIG[ner_model]
    trainer_script = config.get("trainer_script")

    if not trainer_script or not trainer_script.exists():
        print(f"ERROR: Trainer script not found: {trainer_script}")
        return False

    # Ensure prerequisites for training
    print("\n" + "#"*60)
    print("# TRAINING PREREQUISITES")
    print("#"*60)

    if not ensure_cleaned_annotations():
        print("ERROR: Could not prepare cleaned annotations for training")
        return False

    if not ensure_preprocess_data():
        print("ERROR: Could not prepare SNOMED concept mappings for training")
        return False

    print(f"\n{'='*60}")
    print(f"TRAINING {ner_model.upper()} MODEL")
    print(f"{'='*60}")
    print(f"Trainer: {trainer_script}")
    print(f"Output: {config['local_path']}")
    print()

    result = subprocess.run(["python", str(trainer_script)], capture_output=False)

    if result.returncode != 0:
        print(f"ERROR: Training failed for {ner_model}")
        return False

    return config["local_path"].exists()


def resolve_model(ner_model: str, model_arg: str = None) -> str:
    """Resolve model path - checks local, then HuggingFace, then offers training."""
    if model_arg:
        return model_arg

    config = MODEL_CONFIG[ner_model]

    # 1. Check local path first
    if config["local_path"].exists():
        print(f"Found local model: {config['local_path']}")
        return str(config["local_path"])

    # 2. Check HuggingFace
    if config["hf_model"] and check_hf_model_available(config["hf_model"]):
        print(f"Found HuggingFace model: {config['hf_model']}")
        return config["hf_model"]

    # 3. No model found - ask user if they want to train
    print(f"\nNo model found for {ner_model}:")
    print(f"  Local: {config['local_path']} (not found)")
    if config["hf_model"]:
        print(f"  HuggingFace: {config['hf_model']} (not accessible)")
    else:
        print(f"  HuggingFace: (not configured)")

    response = input(f"\nWould you like to train the {ner_model} model? [y/N]: ").strip().lower()

    if response in ("y", "yes"):
        if run_training(ner_model):
            return str(config["local_path"])
        else:
            raise ValueError(f"Training failed for {ner_model}")
    else:
        raise ValueError(f"Model not found for {ner_model}. Run training first or provide --model path.")


def load_entity_types(model_id: str) -> list:
    """Load entity types from local path, HuggingFace, or use defaults."""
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


def run_text_mode(text: str, threshold: float = 0.5, model: str = None):
    """Extract entities from text using GLiNER only."""
    import torch
    from gliner import GLiNER

    # Import helpers from gliner_inference
    sys.path.insert(0, str(STAGE1_DIR / "Gliner"))
    from gliner_inference import extract_mentions_from_text

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = resolve_model("gliner", model)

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


def run_ner_inference(
    output_path: Path,
    notes_path: Path,
    ner_model: str = "gliner",
    model_override: str = None
) -> bool:
    """Run NER inference using the specified model."""
    config = MODEL_CONFIG[ner_model]
    inference_script = config["inference_script"]

    if not inference_script.exists():
        print(f"ERROR: Inference script not found: {inference_script}")
        return False

    model_id = resolve_model(ner_model, model_override)
    print(f"\nRunning {ner_model.upper()} inference with model: {model_id}")

    # Build command based on model type (different CLI interfaces)
    if ner_model == "gliner":
        cmd = [
            "python", str(inference_script),
            "--notes", str(notes_path),
            "--output", str(output_path),
            "--model", model_id,
        ]
    elif ner_model == "gatortron":
        cmd = [
            "python", str(inference_script),
            "--input", str(notes_path),
            "--output", str(output_path),
            "--model", model_id,
        ]
    elif ner_model == "bioclinicalbert":
        cmd = [
            "python", str(inference_script),
            "--input", str(notes_path),
            "--output", str(output_path),
            "--model_dir", model_id,
        ]
    else:
        print(f"ERROR: Unknown NER model: {ner_model}")
        return False

    result = subprocess.run(cmd, capture_output=False)

    if result.returncode != 0:
        print(f"ERROR: {ner_model.upper()} inference failed")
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
        "--ner-model",
        choices=["gliner", "gatortron", "bioclinicalbert"],
        default=DEFAULT_NER_MODEL,
        help="NER model to use for span detection (default: gatortron)"
    )
    parser.add_argument(
        "--model", "-m",
        help="Override model path or HuggingFace ID"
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

    # Prerequisite: Ensure cleaned annotations exist
    print("\n" + "#"*70)
    print("# PREREQUISITE: Cleaned Annotations")
    print("#"*70)
    if not ensure_cleaned_annotations():
        print("ERROR: Could not prepare cleaned annotations")
        sys.exit(1)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model_path = OUTPUT_DIR / f"{args.ner_model}_test_predictions.csv"
    dict_test_path = DICT_TEST_PREDICTIONS
    dict_train_path = DICT_TRAIN_PREDICTIONS
    output_path = Path(args.output) if args.output else OUTPUT_DIR / f"merged_dict_{args.ner_model}.csv"

    # Step 0: Generate predictions if missing
    print("\n" + "#"*70)
    print("# STEP 0: Check/Generate Predictions")
    print("#"*70)

    if model_path.exists():
        print(f"Model predictions: {model_path}")
    else:
        print(f"\nModel predictions not found, generating with {args.ner_model}...")
        if not run_ner_inference(model_path, TEST_NOTES, args.ner_model, args.model):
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
        ], "Preprocess dictionary train")

        dict_filtered = temp_dir / "dict_filtered.csv"

        run_cmd([
            "python", str(STAGE1_DIR / "Rule_based" / "generate_blacklist.py"),
            "--train_pred", str(train_cleaned),
            "--train_gold", str(TRAIN_ANN_CLEANED),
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
