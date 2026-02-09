"""
Inference script for GatorTron-large 4-bit LoRA NER model.
Produces predictions file without evaluation.

Features:
- 4-bit quantization with LoRA adapters
- Overlapping chunk inference
- Deduplication (longest span wins)
"""

import os
import json
import argparse
from pathlib import Path
from typing import List, Tuple, Dict

import numpy as np
import torch
import torch.nn as nn
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel, BitsAndBytesConfig
from peft import PeftModel
from huggingface_hub import hf_hub_download
import warnings
warnings.filterwarnings("ignore")


# =========================
# MODEL LOADING
# =========================

def load_model(model_id: str, device: str = "cuda"):
    """Load GatorTron-large with 4-bit quantization and LoRA adapter."""
    is_local = os.path.exists(model_id)

    # Load config files
    if is_local:
        model_path = Path(model_id)
        with open(model_path / "adapter_config.json") as f:
            adapter_config = json.load(f)
        with open(model_path / "label_config.json") as f:
            label_config = json.load(f)
        classifier_path = model_path / "classifier_head.pt"
    else:
        print(f"Loading from HuggingFace: {model_id}")
        adapter_path = hf_hub_download(repo_id=model_id, filename="adapter_config.json", token=True)
        label_path = hf_hub_download(repo_id=model_id, filename="label_config.json", token=True)
        classifier_path = hf_hub_download(repo_id=model_id, filename="classifier_head.pt", token=True)
        with open(adapter_path) as f:
            adapter_config = json.load(f)
        with open(label_path) as f:
            label_config = json.load(f)

    base_model_name = adapter_config.get("base_model_name_or_path", "UFNLP/gatortron-large")
    num_labels = label_config["num_labels"]

    print(f"Loading base model: {base_model_name}")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    base_model = AutoModel.from_pretrained(
        base_model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )

    print(f"Loading LoRA adapter from: {model_id}")
    model = PeftModel.from_pretrained(base_model, model_id, token=True if not is_local else None)
    model.eval()

    classifier_state = torch.load(classifier_path, map_location="cpu")

    hidden_size = base_model.config.hidden_size
    classifier = nn.Linear(hidden_size, num_labels)

    if "classifier_weight" in classifier_state:
        mapped_state = {
            "weight": classifier_state["classifier_weight"],
            "bias": classifier_state["classifier_bias"],
        }
        classifier.load_state_dict(mapped_state)
    else:
        classifier.load_state_dict(classifier_state)

    classifier = classifier.to(device).half()

    tokenizer = AutoTokenizer.from_pretrained(model_id, token=True if not is_local else None)

    return model, classifier, tokenizer, label_config


# =========================
# INFERENCE
# =========================

def predict_note(
    model,
    classifier,
    tokenizer,
    text: str,
    label_config: dict,
    device: str = "cuda",
    max_len: int = 512,
    stride: int = 128,
) -> List[Dict]:
    """
    Run inference on a single note and extract entities.
    Returns list of span dicts with start, end, text, label, score.
    """
    id2label = {int(k): v for k, v in label_config["id2label"].items()}
    text_len = len(text)

    encoding = tokenizer(
        text,
        max_length=max_len,
        stride=stride,
        truncation=True,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding=True,
        return_tensors="pt",
    )

    all_spans = []
    num_chunks = len(encoding["input_ids"])

    for chunk_idx in range(num_chunks):
        input_ids = encoding["input_ids"][chunk_idx:chunk_idx+1].to(device)
        attention_mask = encoding["attention_mask"][chunk_idx:chunk_idx+1].to(device)
        offsets = encoding["offset_mapping"][chunk_idx].tolist()

        with torch.no_grad():
            transformer = model.base_model.model
            outputs = transformer(input_ids=input_ids, attention_mask=attention_mask)
            if hasattr(outputs, 'last_hidden_state'):
                hidden_states = outputs.last_hidden_state
            else:
                hidden_states = outputs[0]
            logits = classifier(hidden_states.half())
            probs = torch.softmax(logits, dim=-1)
            predictions = torch.argmax(probs, dim=-1)[0].cpu().tolist()
            probs_np = probs[0].cpu().numpy()

        chunk_spans = decode_bio_to_spans(
            predictions=predictions,
            probs=probs_np,
            offsets=offsets,
            id2label=id2label,
            text=text,
            text_len=text_len,
        )
        all_spans.extend(chunk_spans)

    # Trim whitespace and filter short spans
    final_spans = []
    min_span_chars = 2
    for span in all_spans:
        start, end = span["start"], span["end"]

        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1

        if end - start < min_span_chars:
            continue

        final_spans.append({
            "start": start,
            "end": end,
            "text": text[start:end],
            "label": span["label"],
            "score": span["score"],
        })

    return final_spans


def decode_bio_to_spans(
    predictions: List[int],
    probs: np.ndarray,
    offsets: List[Tuple[int, int]],
    id2label: Dict[int, str],
    text: str,
    text_len: int,
) -> List[Dict]:
    """
    Decode BIO predictions to character spans.
    Standard BIO decoding - I- tags without preceding B- are ignored.
    """
    spans = []
    current_span = None

    for i, (pred_id, (char_start, char_end)) in enumerate(zip(predictions, offsets)):
        if char_start == char_end:
            continue

        char_start = max(0, min(char_start, text_len))
        char_end = max(0, min(char_end, text_len))
        if char_end <= char_start:
            continue

        label = id2label[pred_id]
        prob = float(probs[i, pred_id])

        if label.startswith("B-"):
            if current_span is not None:
                spans.append(current_span)
            entity_type = label[2:]
            current_span = {
                "start": char_start,
                "end": char_end,
                "label": entity_type,
                "scores": [prob],
            }

        elif label.startswith("I-"):
            entity_type = label[2:]
            if current_span is not None and current_span["label"] == entity_type:
                current_span["end"] = char_end
                current_span["scores"].append(prob)
            else:
                # I- without matching B- - ignore (standard BIO)
                if current_span is not None:
                    spans.append(current_span)
                current_span = None

        else:  # O label
            if current_span is not None:
                spans.append(current_span)
                current_span = None

    if current_span is not None:
        spans.append(current_span)

    result = []
    for span in spans:
        result.append({
            "start": span["start"],
            "end": span["end"],
            "text": text[span["start"]:span["end"]],
            "label": span["label"],
            "score": float(np.max(span["scores"])),
        })

    return result


# =========================
# DEDUPLICATION
# =========================

def dedup_longest_wins(df: pd.DataFrame, note_col: str = "note_id", start_col: str = "start", end_col: str = "end") -> pd.DataFrame:
    """
    Remove overlapping spans, keeping the longest one.
    """
    if df.empty:
        return df

    kept_rows = []

    for _, group in df.groupby(note_col, sort=False):
        spans = group.to_dict("records")
        spans.sort(key=lambda x: (-(int(x[end_col]) - int(x[start_col])), int(x[start_col])))

        kept_intervals = []
        for span in spans:
            s, e = int(span[start_col]), int(span[end_col])
            if e <= s:
                continue

            overlaps = any(s < ke and ks < e for ks, ke in kept_intervals)

            if not overlaps:
                kept_rows.append(span)
                kept_intervals.append((s, e))

    kept_df = pd.DataFrame(kept_rows)

    if not kept_df.empty:
        kept_df = kept_df.sort_values([note_col, start_col]).reset_index(drop=True)

    return kept_df


# =========================
# MAIN
# =========================

def main():
    parser = argparse.ArgumentParser(description="Run GatorTron-large LoRA NER inference")
    parser.add_argument("--model", type=str, default="snomedproject/gatortron-large_lora",
                        help="HuggingFace model ID or local path")
    parser.add_argument("--input", type=str, required=True,
                        help="Path to input CSV with 'note_id' and 'text' columns")
    parser.add_argument("--output", type=str, required=True,
                        help="Path to output predictions CSV")
    parser.add_argument("--max_len", type=int, default=512)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--no_dedup", action="store_true",
                        help="Skip final deduplication (longest wins)")
    args = parser.parse_args()

    print(f"Using device: {args.device}")

    print(f"Loading model from {args.model}...")
    model, classifier, tokenizer, label_config = load_model(args.model, args.device)

    print(f"Loading notes from {args.input}...")
    notes = pd.read_csv(args.input)
    notes["note_id"] = notes["note_id"].astype(str)

    all_predictions = []
    print("Running inference...")
    for _, row in tqdm(notes.iterrows(), total=len(notes)):
        note_id = str(row["note_id"])
        text = row["text"]

        spans = predict_note(
            model=model,
            classifier=classifier,
            tokenizer=tokenizer,
            text=text,
            label_config=label_config,
            device=args.device,
            max_len=args.max_len,
            stride=args.stride,
        )

        for span in spans:
            all_predictions.append({
                "note_id": note_id,
                "start": span["start"],
                "end": span["end"],
                "text": span["text"],
                "label": span["label"],
                "score": round(span["score"], 4),
            })

    predictions_df = pd.DataFrame(all_predictions)

    if not predictions_df.empty:
        initial_count = len(predictions_df)
        predictions_df = predictions_df.drop_duplicates(subset=["note_id", "start", "end"])
        exact_dups = initial_count - len(predictions_df)
        if exact_dups > 0:
            print(f"Removed {exact_dups} exact duplicates")

        if not args.no_dedup:
            pre_dedup = len(predictions_df)
            predictions_df = dedup_longest_wins(predictions_df)
            dedup_count = pre_dedup - len(predictions_df)
            if dedup_count > 0:
                print(f"Dedup (longest wins): removed {dedup_count} overlapping spans")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    predictions_df.to_csv(args.output, index=False)
    print(f"Saved {len(predictions_df)} predictions to {args.output}")


if __name__ == "__main__":
    main()


# Example usage:
#
# Use HuggingFace model:
# python gatortron_inference.py \
#     --model snomedproject/gatortron-large_lora \
#     --input research/data/mimic-iv_notes_test_set.csv \
#     --output research/results/gatortron_lora_output/gatortron_test_predictions.csv
#
# Or use locally trained model:
# python gatortron_inference.py \
#     --model research/models/gatortron_lora/final_model \
#     --input research/data/mimic-iv_notes_test_set.csv \
#     --output research/results/gatortron_lora_output/gatortron_test_predictions.csv
