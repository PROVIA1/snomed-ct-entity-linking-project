"""
Inference-only script for Bio_ClinicalBERT + CRF
"""

import os
import json
import torch
import pandas as pd
from tqdm import tqdm
from typing import List, Dict, Tuple
from transformers import AutoTokenizer, AutoModel
from torchcrf import CRF
import argparse
import warnings
warnings.filterwarnings("ignore")


class BertCRF(torch.nn.Module):
    def __init__(self, model_name: str, num_labels: int):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.dropout = torch.nn.Dropout(0.1)
        self.classifier = torch.nn.Linear(self.bert.config.hidden_size, num_labels)
        self.crf = CRF(num_labels, batch_first=True)

    @torch.no_grad()
    def predict(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> List[List[int]]:
        mask = attention_mask.bool()
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        emissions = self.classifier(self.dropout(outputs.last_hidden_state))
        return self.crf.decode(emissions, mask=mask)


def load_model(model_dir: str, device: torch.device) -> Tuple[BertCRF, AutoTokenizer, Dict]:
    """Load model, tokenizer, and config."""
    with open(os.path.join(model_dir, "config.json")) as f:
        cfg = json.load(f)

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    model = BertCRF(cfg["model_name"], num_labels=len(cfg["label2id"]))

    ckpt = torch.load(os.path.join(model_dir, "best_model.pt"), map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    id2label = {int(k): v for k, v in cfg["id2label"].items()}

    return model, tokenizer, id2label


def extract_entities_from_bio(
    tokens: List[str],
    labels: List[str],
    offsets: List[Tuple[int, int]],
) -> List[Dict]:
    """Convert BIO labels to entity spans."""
    entities = []
    current_entity = None

    for i, (token, label, (start, end)) in enumerate(zip(tokens, labels, offsets)):
        if start == end:  # Skip special tokens
            continue

        if label.startswith("B-"):
            # Save previous entity
            if current_entity:
                entities.append(current_entity)
            # Start new entity
            entity_type = label[2:]
            current_entity = {
                "start": start,
                "end": end,
                "type": entity_type,
            }
        elif label.startswith("I-") and current_entity:
            entity_type = label[2:]
            if entity_type == current_entity["type"]:
                # Extend current entity
                current_entity["end"] = end
            else:
                # Type mismatch, save and start new
                entities.append(current_entity)
                current_entity = {
                    "start": start,
                    "end": end,
                    "type": entity_type,
                }
        else:  # O label
            if current_entity:
                entities.append(current_entity)
                current_entity = None

    # Don't forget last entity
    if current_entity:
        entities.append(current_entity)

    return entities


def predict_note(
    model: BertCRF,
    tokenizer: AutoTokenizer,
    text: str,
    id2label: Dict[int, str],
    device: torch.device,
    max_len: int = 512,
    stride: int = 128,
) -> List[Dict]:
    """Run inference on a single note and extract entities."""
    enc = tokenizer(
        text,
        max_length=max_len,
        stride=stride,
        truncation=True,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
    )

    all_entities = []
    seen_spans = set()

    for i in range(len(enc["input_ids"])):
        input_ids = torch.tensor([enc["input_ids"][i]], device=device)
        attention_mask = torch.tensor([enc["attention_mask"][i]], device=device)
        offsets = enc["offset_mapping"][i]

        pred_ids = model.predict(input_ids, attention_mask)[0]
        tokens = tokenizer.convert_ids_to_tokens(enc["input_ids"][i])

        # Map predictions back to full sequence
        labels = []
        k = 0
        for j, m in enumerate(attention_mask[0].tolist()):
            if m == 1 and k < len(pred_ids):
                labels.append(id2label[int(pred_ids[k])])
                k += 1
            else:
                labels.append("O")

        # Extract entities from this window
        window_entities = extract_entities_from_bio(tokens, labels, offsets)

        # Deduplicate across windows
        for ent in window_entities:
            span_key = (ent["start"], ent["end"], ent["type"])
            if span_key not in seen_spans:
                seen_spans.add(span_key)
                ent["text"] = text[ent["start"]:ent["end"]]
                all_entities.append(ent)

    # Sort by start position
    all_entities.sort(key=lambda x: x["start"])

    return all_entities


def main():
    parser = argparse.ArgumentParser(description="Run NER inference on clinical notes")
    parser.add_argument("--model_dir", type=str, default="research/models/clinical_ner_type",
                        help="Path to trained model directory")
    parser.add_argument("--input", type=str, required=True,
                        help="Path to input CSV with 'note_id' and 'text' columns")
    parser.add_argument("--output", type=str, required=True,
                        help="Path to output predictions CSV")
    parser.add_argument("--max_len", type=int, default=512)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--device", type=str, default=None,
                        help="Device to use (cuda/cpu). Auto-detected if not specified.")
    args = parser.parse_args()

    # Set device
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load model
    print(f"Loading model from {args.model_dir}...")
    model, tokenizer, id2label = load_model(args.model_dir, device)

    # Load input notes
    print(f"Loading notes from {args.input}...")
    notes = pd.read_csv(args.input)
    notes["note_id"] = notes["note_id"].astype(str)

    # Run inference
    all_predictions = []
    print("Running inference...")
    for _, row in tqdm(notes.iterrows(), total=len(notes)):
        note_id = str(row["note_id"])
        text = row["text"]

        entities = predict_note(
            model=model,
            tokenizer=tokenizer,
            text=text,
            id2label=id2label,
            device=device,
            max_len=args.max_len,
            stride=args.stride,
        )

        for ent in entities:
            all_predictions.append({
                "note_id": note_id,
                "start": ent["start"],
                "end": ent["end"],
                "text": ent["text"],
                "type": ent["type"],
            })

    # Save predictions
    predictions_df = pd.DataFrame(all_predictions)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    predictions_df.to_csv(args.output, index=False)
    print(f"Saved {len(predictions_df)} predictions to {args.output}")


if __name__ == "__main__":
    main()


# python research/scripts/mention_detection/clinical_ner_with_type/predict_clinical_ner_type.py \
#     --input research/data/mimic-iv_notes_test_set.csv \
#     --output research/results/bioclinical_bert_output/bioclinicalbert_test_predictions.csv