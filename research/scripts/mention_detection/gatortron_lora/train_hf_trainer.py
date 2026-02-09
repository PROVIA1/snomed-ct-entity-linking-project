"""
Training script for GatorTron NER with 4-bit quantization and LoRA.

This produces a model compatible with predict_gatortron_large_lora.py inference script.

Features:
- 4-bit quantization (QLoRA) for memory efficiency (~16GB VRAM)
- LoRA adapters for parameter-efficient fine-tuning
- HuggingFace Trainer integration
- Push to HuggingFace Hub support

Usage:
    # Standard training
    python train_hf_trainer.py

    # With custom model
    python train_hf_trainer.py --model_name UFNLP/gatortron-large

    # Push to HuggingFace Hub
    python train_hf_trainer.py --push_to_hub --hub_model_id your-username/gatortron-ner-lora

Model Configuration (matches Proviakad/gatortron-large_4_bits_lora):
    - Base model: UFNLP/gatortron-large
    - LoRA rank (r): 8
    - LoRA alpha: 16
    - LoRA dropout: 0.1
    - Target modules: query, value, key, dense
    - 4-bit quantization: NF4 with double quantization
"""

import os
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import KFold
from sklearn.metrics import precision_recall_fscore_support

from transformers import (
    AutoConfig,
    AutoModel,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForTokenClassification,
    EarlyStoppingCallback,
    BitsAndBytesConfig,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType,
)

from data import (
    ChunkedDataset,
    add_concept_class,
    parallel_convert_labels_tokens,
)


# =============================================================================
# Model Definition
# =============================================================================

class GatorTronLoRAForTokenClassification(nn.Module):
    """
    GatorTron model with LoRA adapters and token classification head.

    Uses 4-bit quantization for memory efficiency.
    """

    def __init__(
        self,
        model_name: str,
        num_labels: int,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
        target_modules: list = None,
    ):
        super().__init__()
        self.num_labels = num_labels
        self.model_name = model_name

        # Default target modules for GatorTron (BERT-like architecture)
        if target_modules is None:
            target_modules = ["query", "value", "key", "dense"]

        # 4-bit quantization config (QLoRA)
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )

        # Load config
        self.config = AutoConfig.from_pretrained(
            model_name,
            trust_remote_code=True,
        )

        # Load base model with 4-bit quantization
        print(f"Loading {model_name} with 4-bit quantization...")
        self.model = AutoModel.from_pretrained(
            model_name,
            config=self.config,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )

        # Prepare for k-bit training
        self.model = prepare_model_for_kbit_training(self.model)

        # LoRA config
        lora_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
            bias="none",
            task_type=TaskType.TOKEN_CLS,
        )

        # Apply LoRA
        print(f"Applying LoRA (r={lora_r}, alpha={lora_alpha}, dropout={lora_dropout})")
        print(f"Target modules: {target_modules}")
        self.model = get_peft_model(self.model, lora_config)
        self.model.print_trainable_parameters()

        # Classification head (trained fully, not with LoRA)
        self.classifier = nn.Linear(self.config.hidden_size, num_labels)
        self.classifier = self.classifier.to(torch.float16)

        # Store LoRA config for saving
        self.lora_config = {
            "r": lora_r,
            "alpha": lora_alpha,
            "dropout": lora_dropout,
            "target_modules": target_modules,
        }

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        # Get hidden states from base model (with LoRA applied)
        # Note: MegatronBert doesn't accept labels, so we handle loss ourselves
        outputs = self.model.base_model.model(input_ids=input_ids, attention_mask=attention_mask)

        if hasattr(outputs, 'last_hidden_state'):
            sequence_output = outputs.last_hidden_state
        else:
            sequence_output = outputs[0]

        logits = self.classifier(sequence_output.to(self.classifier.weight.dtype))

        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))

        return {"loss": loss, "logits": logits}

    def save_pretrained(self, save_directory: str):
        """Save LoRA adapters, classifier head, and configs."""
        save_directory = Path(save_directory)
        save_directory.mkdir(parents=True, exist_ok=True)

        # Save LoRA adapters
        self.model.save_pretrained(save_directory)

        # Save classifier head separately
        classifier_path = save_directory / "classifier_head.pt"
        torch.save({
            "classifier_weight": self.classifier.weight.data.cpu(),
            "classifier_bias": self.classifier.bias.data.cpu(),
        }, classifier_path)
        print(f"Saved classifier head to {classifier_path}")


# =============================================================================
# Training Utilities
# =============================================================================

def preprocess_logits_for_metrics(logits, labels):
    """Convert logits to predictions before accumulation to save memory."""
    if isinstance(logits, dict):
        logits = logits["logits"]
    if isinstance(logits, tuple):
        logits = logits[0]
    return logits.argmax(dim=-1)


def compute_metrics(eval_pred):
    """Compute precision, recall, F1 for evaluation."""
    predictions, labels = eval_pred

    # Flatten and filter out ignored tokens (-100)
    true_predictions = []
    true_labels = []
    for prediction, label in zip(predictions, labels):
        for pred, lab in zip(prediction, label):
            if lab != -100:
                true_predictions.append(pred)
                true_labels.append(lab)

    precision, recall, f1, _ = precision_recall_fscore_support(
        true_labels, true_predictions, average='macro', zero_division=0
    )

    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
    }


# =============================================================================
# Custom Trainer for LoRA
# =============================================================================

class LoRATrainer(Trainer):
    """Custom trainer that handles LoRA model saving correctly."""

    def save_model(self, output_dir=None, _internal_call=False):
        """Override to save LoRA adapters and classifier head."""
        if output_dir is None:
            output_dir = self.args.output_dir

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save the model (LoRA adapters + classifier)
        self.model.save_pretrained(output_dir)

        # Save tokenizer
        if self.tokenizer is not None:
            self.tokenizer.save_pretrained(output_dir)


# =============================================================================
# Main Training Function
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Train GatorTron NER with LoRA")

    # Model arguments
    parser.add_argument("--model_name", type=str, default="UFNLP/gatortron-large",
                        help="Base model name")
    parser.add_argument("--lora_r", type=int, default=8,
                        help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=16,
                        help="LoRA alpha")
    parser.add_argument("--lora_dropout", type=float, default=0.1,
                        help="LoRA dropout")

    # Data arguments (run from project root)
    parser.add_argument("--note_path", type=str,
                        default="research/data/mimic-iv_notes_training_set.csv")
    parser.add_argument("--annotations_path", type=str,
                        default="research/data/train_annotations_cleaned.csv")
    parser.add_argument("--sctid_syn_path", type=str,
                        default="research/data/gatortron_lora_data",
                        help="Path to SNOMED concept type mappings (will be created if not exists)")
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--chunk_stride", type=int, default=128)
    parser.add_argument("--n_fold", type=int, default=4)
    parser.add_argument("--fold", type=int, default=0)

    # Training arguments
    parser.add_argument("--output_dir", type=str, default="research/models/gatortron_lora")
    parser.add_argument("--num_train_epochs", type=int, default=30)
    parser.add_argument("--per_device_train_batch_size", type=int, default=4)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=2e-4,
                        help="Learning rate (higher for LoRA, typically 1e-4 to 3e-4)")
    parser.add_argument("--warmup_steps", type=int, default=100)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Limit samples for testing")

    # Hub arguments
    parser.add_argument("--push_to_hub", action="store_true")
    parser.add_argument("--hub_model_id", type=str, default=None)
    parser.add_argument("--hub_token", type=str, default=None)
    parser.add_argument("--hub_private", action="store_true")

    args = parser.parse_args()

    # Validate hub arguments
    if args.push_to_hub and not args.hub_model_id:
        raise ValueError("--hub_model_id required when --push_to_hub is set")

    # Load tokenizer
    print(f"Loading tokenizer: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)

    # Load and preprocess data
    print("Loading data...")
    note_df = pd.read_csv(args.note_path)
    ann_df = pd.read_csv(args.annotations_path)
    ann_df = add_concept_class(ann_df, args.sctid_syn_path)

    if args.max_samples:
        note_df = note_df.head(args.max_samples)
        ann_df = ann_df[ann_df["note_id"].isin(note_df["note_id"])]
        print(f"Limited to {len(note_df)} notes")

    # Create folds
    Fold = KFold(n_splits=args.n_fold, shuffle=True, random_state=42)
    X = np.array(range(len(note_df)))
    for n, (_, val_index) in enumerate(Fold.split(X)):
        note_df.loc[val_index, "fold"] = int(n)
    note_df["fold"] = note_df["fold"].astype(int)

    # Tokenize
    print("Tokenizing...")
    tdf = parallel_convert_labels_tokens(tokenizer, note_df, ann_df, n_jobs=4)

    # Create train/val splits
    folds = list(range(args.n_fold))
    val_fold = folds.pop(args.fold)
    train_fold = folds

    train_dataset = ChunkedDataset(
        tokenizer=tokenizer,
        fold=train_fold,
        df=tdf,
        max_len=args.max_length,
        stride=args.chunk_stride,
        repeat=5,
    )

    eval_dataset = ChunkedDataset(
        tokenizer=tokenizer,
        fold=val_fold,
        df=tdf,
        max_len=args.max_length,
        stride=args.chunk_stride,
        repeat=1,
    )

    num_labels = len(train_dataset.label2id)
    print(f"Number of labels: {num_labels}")

    # Create model
    print(f"Creating model with LoRA...")
    model = GatorTronLoRAForTokenClassification(
        model_name=args.model_name,
        num_labels=num_labels,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )

    # Data collator
    data_collator = DataCollatorForTokenClassification(
        tokenizer=tokenizer,
        max_length=args.max_length,
    )

    # Training arguments
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,

        # Use bf16 for training (bf16 doesn't need gradient scaling, works better with QLoRA)
        # Fall back to no mixed precision if bf16 not supported
        fp16=False,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),

        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        eval_accumulation_steps=10,

        logging_dir=f"{args.output_dir}/logs",
        logging_steps=50,
        report_to=["tensorboard"],

        gradient_checkpointing=False,
        optim="paged_adamw_8bit",

        seed=42,
        save_total_limit=3,
        remove_unused_columns=False,
        dataloader_num_workers=4,

        push_to_hub=False,
    )

    # Create trainer
    trainer = LoRATrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        preprocess_logits_for_metrics=preprocess_logits_for_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
        tokenizer=tokenizer,
    )

    # Train
    print("Starting training...")
    trainer.train()

    # Save final model
    final_model_path = Path(args.output_dir) / "final_model"
    print(f"Saving final model to {final_model_path}")
    trainer.save_model(final_model_path)

    # Save label config
    label_config = {
        "label2id": train_dataset.label2id,
        "id2label": {str(v): k for k, v in train_dataset.label2id.items()},
        "num_labels": num_labels,
        "lora_config": model.lora_config,
        "base_model": args.model_name,
    }
    with open(final_model_path / "label_config.json", "w") as f:
        json.dump(label_config, f, indent=2)
    print(f"Saved label config")

    # Push to HuggingFace Hub
    if args.push_to_hub:
        print(f"Pushing to HuggingFace Hub: {args.hub_model_id}")

        from huggingface_hub import HfApi, upload_folder

        api = HfApi()
        api.create_repo(
            repo_id=args.hub_model_id,
            exist_ok=True,
            private=args.hub_private,
            token=args.hub_token,
        )

        # Create README
        readme_content = f"""---
base_model: {args.model_name}
library_name: peft
tags:
- medical
- clinical
- ner
- lora
- 4-bit
- snomed-ct
- gatortron
pipeline_tag: token-classification
---

# GatorTron Clinical NER (4-bit LoRA)

Fine-tuned [{args.model_name}](https://huggingface.co/{args.model_name}) for clinical Named Entity Recognition using QLoRA.

## Model Details

- **Base model**: {args.model_name}
- **Method**: QLoRA (4-bit quantization + LoRA)
- **LoRA rank (r)**: {args.lora_r}
- **LoRA alpha**: {args.lora_alpha}
- **LoRA dropout**: {args.lora_dropout}
- **Target modules**: query, value, key, dense

## Labels

| Label | Description |
|-------|-------------|
| B-find, I-find | Clinical finding/disorder |
| B-proc, I-proc | Medical procedure |
| B-body, I-body | Body structure |
| O | Outside entity |

## Usage

```python
from predict_gatortron_large_lora import load_model, predict_note

model, classifier, tokenizer, label_config = load_model("{args.hub_model_id}")

text = "Patient presents with chest pain and shortness of breath."
entities = predict_note(model, classifier, tokenizer, text, label_config)
for ent in entities:
    print(f"{{ent.start}}-{{ent.end}}: {{ent.text}} ({{ent.label}})")
```

## Training

- Dataset: MIMIC-IV clinical notes with SNOMED CT annotations
- Epochs: {args.num_train_epochs}
- Batch size: {args.per_device_train_batch_size} x {args.gradient_accumulation_steps} (effective)
- Learning rate: {args.learning_rate}
"""
        with open(final_model_path / "README.md", "w") as f:
            f.write(readme_content)

        # Upload
        upload_folder(
            folder_path=str(final_model_path),
            repo_id=args.hub_model_id,
            token=args.hub_token,
        )
        print(f"Model pushed to: https://huggingface.co/{args.hub_model_id}")

    print("Training complete!")


if __name__ == "__main__":
    main()
