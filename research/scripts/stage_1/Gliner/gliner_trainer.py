#!/usr/bin/env python3
"""
GLiNER training script for clinical NER.

Fine-tunes Ihor/gliner-biomed-large-v1.0 with:
- 3-label entity types (proc/find/body)
- Overlapping token windows for long notes
- Early stopping on eval_loss

Outputs:
  research/data/gliner_data/{train,val}.json
  research/models/gliner/final_model/
"""

import os
import json
import random
import logging
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from torch.utils.data import Dataset
from sklearn.model_selection import KFold

from gliner import GLiNER
from gliner.training import Trainer, TrainingArguments
from transformers import EarlyStoppingCallback, AutoTokenizer
import transformers
import gliner

from gliner.data_processing.collator import UniEncoderSpanDataCollator

# Import shared data utilities
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from data import add_concept_class


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


# ============================================================================
# VERSION LOGGING (helps catch transformers/gliner mismatches)
# ============================================================================

def log_versions() -> None:
    logger.info(f"GLiNER version: {getattr(gliner, '__version__', 'unknown')}")
    logger.info(f"Transformers version: {getattr(transformers, '__version__', 'unknown')}")
    logger.info(f"Torch version: {getattr(torch, '__version__', 'unknown')}")


# ============================================================================
# TOKENIZATION + SPAN MAPPING (ROBUST OFFSETS)
# ============================================================================

def tokenize_with_offsets(text: str) -> Tuple[List[str], List[Tuple[int, int]]]:
    """
    Whitespace tokenization preserving exact [start,end) char offsets for each token.
    Handles multiple spaces, tabs, and newlines correctly.
    """
    tokens: List[str] = []
    offsets: List[Tuple[int, int]] = []
    i, n = 0, len(text)

    while i < n:
        while i < n and text[i].isspace():
            i += 1
        if i >= n:
            break

        start = i
        while i < n and not text[i].isspace():
            i += 1
        end = i

        tokens.append(text[start:end])
        offsets.append((start, end))

    return tokens, offsets


def trim_span_whitespace(text: str, start: int, end: int) -> Tuple[int, int]:
    """Trim leading/trailing whitespace inside [start,end) span."""
    n = len(text)
    start = max(0, min(int(start), n))
    end = max(0, min(int(end), n))
    if start >= end:
        return start, start

    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1

    return start, end


def char_span_to_token_span_overlap(
    char_start: int,
    char_end: int,
    offsets: List[Tuple[int, int]],
) -> Tuple[Optional[int], Optional[int]]:
    """
    Map [char_start,char_end) to token indices [start_tok,end_tok] (inclusive end)
    by ANY overlap with token spans (robust, but can slightly over-extend).
    """
    start_tok = None
    end_tok = None

    for idx, (t_start, t_end) in enumerate(offsets):
        if char_start < t_end and char_end > t_start:  # overlap
            if start_tok is None:
                start_tok = idx
            end_tok = idx

    return start_tok, end_tok


def char_span_to_token_span_strict(
    char_start: int,
    char_end: int,
    offsets: List[Tuple[int, int]],
) -> Tuple[Optional[int], Optional[int]]:
    """
    Stricter mapping: start/end by overlap, but require interior tokens to be fully contained.
    This can drop more spans but reduces over-extension.
    """
    start_tok, end_tok = char_span_to_token_span_overlap(char_start, char_end, offsets)
    if start_tok is None or end_tok is None:
        return None, None

    for idx in range(start_tok + 1, end_tok):
        t_start, t_end = offsets[idx]
        if not (t_start >= char_start and t_end <= char_end):
            return None, None

    return start_tok, end_tok


# ============================================================================
# CHUNKING (TOKEN WINDOWS WITH OVERLAP)  
# ============================================================================

def chunk_tokens_with_overlap(
    tokens: List[str],
    ner_spans: List[List],
    max_tokens: int = 512,
    stride: int = 128,
) -> List[Dict]:
    """
    Split long token sequences into overlapping windows and remap token-level ner spans.

    tokens: full token list
    ner_spans: list of [start_tok, end_tok, label] in full-token indices
    max_tokens: window size
    stride: overlap size (step = max_tokens - stride)

    Returns list of {"tokenized_text": window_tokens, "ner": window_spans}
    """
    assert 0 <= stride < max_tokens, "stride must be in [0, max_tokens)"
    out: List[Dict] = []

    n = len(tokens)
    step = max_tokens - stride
    start = 0

    while start < n:
        end = min(start + max_tokens, n)
        window_tokens = tokens[start:end]

        window_spans: List[List] = []
        for s, e, lab in ner_spans:
            # span completely outside this window
            if e < start or s >= end:
                continue

            # clamp span to window and remap to window-relative indices
            ws = max(s, start) - start
            we = min(e, end - 1) - start
            if ws <= we:
                window_spans.append([ws, we, lab])

        # keep only windows that have at least one entity
        if window_spans:
            out.append({"tokenized_text": window_tokens, "ner": window_spans})

        if end == n:
            break
        start += step

    return out


# ============================================================================
# DATA PREP (SPLIT BY NOTE_ID)
# ============================================================================

def _require_columns(df: pd.DataFrame, cols: List[str], name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name} missing required columns: {missing}. Found: {list(df.columns)}")


def prepare_data(
    notes_path: str,
    annotations_path: str,
    sctid_syn_dir: str,
    output_dir: str,
    seed: int = 42,
    n_fold: int = 4,
    val_fold: int = 0,
    trim_annotation_whitespace: bool = True,
    strict_span_mapping: bool = False,
    # chunk settings
    chunk_max_tokens: int = 512,
    chunk_stride: int = 128,
    dataset_repeat: int = 5,
) -> List[str]:
    """
    Creates note-level examples and splits by note_id.
    Each note is chunked into overlapping windows (token-level) .
    """
    logger.info("Loading CSVs...")
    notes_df = pd.read_csv(notes_path)
    ann_df = pd.read_csv(annotations_path)

    _require_columns(notes_df, ["note_id", "text"], "notes CSV")
    _require_columns(ann_df, ["note_id", "start", "end", "concept_id"], "annotations CSV")

    ann_df = ann_df.dropna(subset=["note_id", "start", "end", "concept_id"]).copy()

    # Apply same concept class mapping as GatorTron
    ann_df = add_concept_class(ann_df, sctid_syn_dir)

    entity_types = sorted(ann_df["cls"].astype(str).unique().tolist())
    logger.info(f"Entity types (same as GatorTron): {entity_types}")

    grouped = ann_df.groupby("note_id")

    # store list-of-chunks per note_id
    examples_by_note: Dict[str, List[Dict]] = {}
    skipped_notes = 0
    skipped_annotations = 0
    total_annotations = 0
    kept_annotations = 0

    mapper = char_span_to_token_span_strict if strict_span_mapping else char_span_to_token_span_overlap
    logger.info(f"Span mapping mode: {'STRICT' if strict_span_mapping else 'OVERLAP'}")
    logger.info(f"Trim annotation whitespace: {trim_annotation_whitespace}")
    logger.info(f"Chunking: max_tokens={chunk_max_tokens}, stride={chunk_stride}")

    for _, row in tqdm(notes_df.iterrows(), total=len(notes_df), desc="Building note examples"):
        note_id = row["note_id"]
        text = row["text"]

        if not isinstance(text, str) or len(text.strip()) < 10:
            skipped_notes += 1
            continue

        if note_id not in grouped.groups:
            skipped_notes += 1
            continue

        tokens, offsets = tokenize_with_offsets(text)
        if not tokens:
            skipped_notes += 1
            continue

        note_anns = grouped.get_group(note_id)

        ner_spans = []
        for _, ann in note_anns.iterrows():
            total_annotations += 1

            try:
                char_start = int(ann["start"])
                char_end = int(ann["end"])
            except Exception:
                skipped_annotations += 1
                continue

            if trim_annotation_whitespace:
                char_start, char_end = trim_span_whitespace(text, char_start, char_end)

            if char_start < 0 or char_end > len(text) or char_start >= char_end:
                skipped_annotations += 1
                continue

            label = str(ann["cls"]).strip()  # Use cls (same as GatorTron)

            start_tok, end_tok = mapper(char_start, char_end, offsets)
            if start_tok is None or end_tok is None:
                skipped_annotations += 1
                continue

            ner_spans.append([start_tok, end_tok, label])
            kept_annotations += 1

        if not ner_spans:
            skipped_notes += 1
            continue

        # chunk the note into overlapping windows and remap spans
        chunks = chunk_tokens_with_overlap(
            tokens=tokens,
            ner_spans=ner_spans,
            max_tokens=chunk_max_tokens,
            stride=chunk_stride,
        )
        if not chunks:
            skipped_notes += 1
            continue

        examples_by_note[str(note_id)] = chunks

    logger.info(f"Prepared note examples (notes with >=1 chunk): {len(examples_by_note)}")
    logger.info(f"Notes skipped: {skipped_notes}")
    logger.info(f"Annotations total: {total_annotations} | kept: {kept_annotations} | skipped: {skipped_annotations}")

    # Use same KFold split as GatorTron for fair comparison
    # KFold is applied to the original notes_df order, not just examples_by_note
    logger.info(f"Using KFold split (n_fold={n_fold}, val_fold={val_fold}, seed={seed}) - same as GatorTron")

    Fold = KFold(n_splits=n_fold, shuffle=True, random_state=seed)
    X = np.array(range(len(notes_df)))
    fold_assignments = {}
    for n, (_, val_index) in enumerate(Fold.split(X)):
        for idx in val_index:
            note_id = str(notes_df.iloc[idx]["note_id"])
            fold_assignments[note_id] = n

    # Split: val_fold for validation, others for training
    train_ids = [nid for nid in examples_by_note.keys() if fold_assignments.get(nid, -1) != val_fold]
    val_ids = [nid for nid in examples_by_note.keys() if fold_assignments.get(nid, -1) == val_fold]

    # flatten chunks into a single list for each split
    train_data = [ex for i in train_ids for ex in examples_by_note[i]]
    val_data = [ex for i in val_ids for ex in examples_by_note[i]]

    # Repeat training data same as GatorTron
    train_data_original_len = len(train_data)
    train_data = train_data * dataset_repeat
    logger.info(f"Training data repeated {dataset_repeat}x: {train_data_original_len} -> {len(train_data)} chunks")

    logger.info(f"KFold split -> Train: {len(train_ids)} notes ({len(train_data)} chunks) | "
                f"Val: {len(val_ids)} notes ({len(val_data)} chunks)")

    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "train.json"), "w", encoding="utf-8") as f:
        json.dump(train_data, f, indent=2, ensure_ascii=False)
    with open(os.path.join(output_dir, "val.json"), "w", encoding="utf-8") as f:
        json.dump(val_data, f, indent=2, ensure_ascii=False)
    with open(os.path.join(output_dir, "entity_types.json"), "w", encoding="utf-8") as f:
        json.dump(entity_types, f, indent=2, ensure_ascii=False)

    logger.info(f"Saved prepared data to: {output_dir}")
    return entity_types


# ============================================================================
# TRAINING
# ============================================================================

class JsonListDataset(Dataset):
    """HF Trainer-friendly wrapper around list[dict]."""
    def __init__(self, items: List[Dict]):
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict:
        return self.items[idx]


def train_model(
    train_path: str,
    val_path: str,
    entity_types: List[str],
    output_dir: str,
    model_name: str = "Ihor/gliner-biomed-large-v1.0",
    num_epochs: int = 10,
    batch_size: int = 1,                 #  lower to reduce OOM;
    learning_rate: float = 5e-6,
    gradient_accumulation_steps: int = 16,  #  keeps effective batch ~16
    early_stopping_patience_epochs: int = 3,
    logging_steps: int = 50,
    use_bf16_if_available: bool = True,     #  4090 supports bf16
):
    use_cuda = torch.cuda.is_available()
    logger.info(f"CUDA available: {use_cuda}")
    if use_cuda:
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    with open(train_path, "r", encoding="utf-8") as f:
        train_data = json.load(f)
    with open(val_path, "r", encoding="utf-8") as f:
        val_data = json.load(f)

    logger.info(f"Train chunks: {len(train_data)} | Val chunks: {len(val_data)}")
    logger.info(f"Training labels (graph_type): {entity_types}")

    logger.info(f"Loading model: {model_name}")
    model = GLiNER.from_pretrained(model_name)

    # Use slow tokenizer (avoids SentencePiece fast tokenizer byte-fallback warning)
    tokenizer = AutoTokenizer.from_pretrained(model.config.model_name, use_fast=False)

    # Optional: gradient checkpointing (try both patterns)
    try:
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
            logger.info("Enabled model.gradient_checkpointing_enable()")
    except Exception as e:
        logger.warning(f"Could not enable model gradient checkpointing: {e}")

    try:
        if hasattr(model, "token_rep_layer") and hasattr(model.token_rep_layer, "gradient_checkpointing_enable"):
            model.token_rep_layer.gradient_checkpointing_enable()
            logger.info("Enabled token_rep_layer gradient checkpointing")
    except Exception as e:
        logger.warning(f"Could not enable token_rep_layer gradient checkpointing: {e}")

    os.makedirs(output_dir, exist_ok=True)

    # Mixed precision choice
    bf16 = bool(use_cuda and use_bf16_if_available and torch.cuda.is_bf16_supported())
    fp16 = bool(use_cuda and not bf16)

    training_args = TrainingArguments(
        output_dir=output_dir,
        do_train=True,
        do_eval=True,

        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,   #
        gradient_accumulation_steps=gradient_accumulation_steps,

        learning_rate=learning_rate,
        weight_decay=0.01,
        num_train_epochs=float(num_epochs),

        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,  # Only keep the last checkpoint

        logging_strategy="steps",
        logging_steps=logging_steps,

        warmup_steps=100,
        lr_scheduler_type="cosine",

        bf16=bf16,
        fp16=fp16,

        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,

        remove_unused_columns=False,
        report_to=[],
    )

    #  Correct concrete collator for your model type (UniEncoderSpanGLiNER)
    data_collator = UniEncoderSpanDataCollator(
        config=model.config,
        data_processor=model.data_processor,
        prepare_labels=True,
        prepare_entities=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=JsonListDataset(train_data),
        eval_dataset=JsonListDataset(val_data),
        data_collator=data_collator,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=early_stopping_patience_epochs)],
    )

    logger.info("Starting training...")
    trainer.train()

    # === Save best model safely ===
    final_model_path = os.path.join(output_dir, "final_model")
    os.makedirs(final_model_path, exist_ok=True)

    if hasattr(trainer, "save_model"):
        logger.info("Saving best model via trainer.save_model(...)")
        trainer.save_model(final_model_path)
    else:
        logger.info("Saving best model via trainer.model.save_pretrained(...)")
        trainer.model.save_pretrained(final_model_path)

    with open(os.path.join(final_model_path, "entity_types.json"), "w", encoding="utf-8") as f:
        json.dump(entity_types, f, indent=2, ensure_ascii=False)

    logger.info("Training complete.")
    return trainer.model


# ============================================================================
# MAIN
# ============================================================================

def main():
    # Data paths relative to project root (run from project root)
    NOTES_PATH = "research/data/mimic-iv_notes_training_set.csv"
    ANNOTATIONS_PATH = "research/data/train_annotations_cleaned.csv"
    SCTID_SYN_DIR = "research/data/preprocess_data"

    DATA_OUTPUT_DIR = "research/data/gliner_data"
    MODEL_OUTPUT_DIR = "research/models/gliner"

    log_versions()

    logger.info("=" * 70)
    logger.info("STEP 1: DATA PREPARATION (same as GatorTron)")
    logger.info("=" * 70)
    entity_types = prepare_data(
        notes_path=NOTES_PATH,
        annotations_path=ANNOTATIONS_PATH,
        sctid_syn_dir=SCTID_SYN_DIR,
        output_dir=DATA_OUTPUT_DIR,
        seed=42,
        n_fold=4,      # Same as GatorTron
        val_fold=0,    # Same as GatorTron
        trim_annotation_whitespace=True,
        strict_span_mapping=False,
        # Use same chunking as GatorTron
        chunk_max_tokens=512,
        chunk_stride=128,
        dataset_repeat=5,  # Same as GatorTron
    )

    if len(entity_types) != 3:
        logger.warning(f"Expected 3 graph_type labels, but found {len(entity_types)}: {entity_types}")

    logger.info("\n" + "=" * 70)
    logger.info("STEP 2: MODEL TRAINING (early stopping on eval_loss)")
    logger.info("=" * 70)
    train_model(
        train_path=os.path.join(DATA_OUTPUT_DIR, "train.json"),
        val_path=os.path.join(DATA_OUTPUT_DIR, "val.json"),
        entity_types=entity_types,
        output_dir=MODEL_OUTPUT_DIR,
        model_name="Ihor/gliner-biomed-large-v1.0",
        num_epochs=30,  # Same as GatorTron
        batch_size=1,
        learning_rate=5e-6,
        gradient_accumulation_steps=16,
        early_stopping_patience_epochs=3,
        logging_steps=50,
        use_bf16_if_available=True,
    )

    logger.info("\n" + "=" * 70)
    logger.info("COMPLETE!")
    logger.info("=" * 70)
    logger.info(f"Prepared data: {DATA_OUTPUT_DIR}/")
    logger.info(f"Final (best) model: {MODEL_OUTPUT_DIR}/final_model/")


if __name__ == "__main__":
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    main()

