"""
Training script for Bio_ClinicalBERT + CRF for Medical NER
Goal: Achieve precise span-level entity recognition
"""

import os
import numpy as np
import pandas as pd
import torch
import torchcrf
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer, 
    AutoModel,
    get_linear_schedule_with_warmup
)
from torch.optim import AdamW
from torchcrf import CRF
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import json
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
from typing import List, Tuple, Dict
import warnings
warnings.filterwarnings('ignore')

import torch

print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("Using GPU:", torch.cuda.get_device_name(0))
else:
    print("⚠ Using CPU only")


# Set random seeds for reproducibility
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

class Config:
    """Configuration for training"""
    # Model settings
    MODEL_NAME = "emilyalsentzer/Bio_ClinicalBERT"
    MAX_LEN = 512  # Maximum sequence length
    BATCH_SIZE = 8
    ACCUMULATION_STEPS = 4  # Effective batch size = 32
    
    # Training settings
    EPOCHS = 15  
    LEARNING_RATE = 3e-5
    WARMUP_RATIO = 0.1
    WEIGHT_DECAY = 0.01
    MAX_GRAD_NORM = 1.0
    
    # Early stopping
    EARLY_STOPPING_PATIENCE = 3  # Stop if no improvement for 3 epochs
    
  
   
    TRAIN_ANNOTATIONS = "research/data/train_annotations.csv"
    TRAIN_NOTES = "research/data/mimic-iv_notes_training_set.csv"
    OUTPUT_DIR = "research/models/clinical_ner_biocl_bert_crf"
    
    # Device
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Data split
    VAL_SPLIT = 0.15
    TEST_SPLIT = 0.15


class NERDataProcessor:
    """Process raw data into NER format with BIO tagging"""
    
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        
    def load_data(self, notes_path: str, annotations_path: str) -> pd.DataFrame:
        """
        Load notes and annotations
        CRITICAL: Force note_id to string for consistency (simpler + safer)
        """
        notes = pd.read_csv(notes_path)
        annotations = pd.read_csv(annotations_path)
        
        # Force note_id to string everywhere (avoids type mismatches)
        notes['note_id'] = notes['note_id'].astype(str)
        annotations['note_id'] = annotations['note_id'].astype(str)
        
        print(f"Loaded {len(notes)} notes and {len(annotations)} annotations")
        return notes, annotations
    
    def create_bio_tags(self, text: str, entities: List[Tuple[int, int]]) -> List[Tuple[str, str]]:
        """
        Create BIO tags for text with character-level entity spans
        Pure mention detection - only needs (start, end) positions
        
        Args:
            text: Clinical note text
            entities: List of (start, end) character positions
            
        Returns:
            List of (token, tag) tuples
        """
        # Sort entities by start position
        entities = sorted(entities, key=lambda x: x[0])
        
        # Create character-level labels
        char_labels = ['O'] * len(text)
        for start, end in entities:
            if 0 <= start < end <= len(text):
                char_labels[start] = 'B-MENTION'
                for i in range(start + 1, end):
                    char_labels[i] = 'I-MENTION'
        
        # Tokenize with offset mapping to align tokens with character positions
        encoding = self.tokenizer(
            text,
            return_offsets_mapping=True,
            add_special_tokens=False,
            truncation=False
        )
        
        tokens = self.tokenizer.convert_ids_to_tokens(encoding['input_ids'])
        offset_mapping = encoding['offset_mapping']
        
        # Assign BIO tags to tokens based on character labels
        token_labels = []
        prev_end = 0  # Track previous token end to detect subword boundaries
        
        for token, (start, end) in zip(tokens, offset_mapping):
            if start == end:  # Special token or padding
                token_labels.append('O')
                prev_end = end
                continue
            
            # Get labels for characters covered by this token
            token_char_labels = char_labels[start:end]
            
            # Check if this is a continuation subword (starts right after previous token)
            is_continuation = (start == prev_end) and prev_end > 0
            
            # Determine token label
            if any('B-' in label for label in token_char_labels):
                # This token starts an entity
                if is_continuation and len(token_labels) > 0 and token_labels[-1].startswith('I-'):
                    # Previous token was also in an entity - this is subword continuation
                    # Still mark as B- because it's the start of a new entity in the text
                    token_labels.append('B-MENTION')
                else:
                    token_labels.append('B-MENTION')
            elif any('I-' in label for label in token_char_labels):
                # This token continues an entity
                token_labels.append('I-MENTION')
            else:
                token_labels.append('O')
            
            prev_end = end
        
        return list(zip(tokens, token_labels))
    
    def process_note(self, note_id: str, text: str, annotations: pd.DataFrame, 
                     max_len: int) -> List[Dict]:
        """
        Process a single note into training examples with sliding window
        Pure mention detection - only needs (start, end) positions
        """
        # Get entities for this note (only start, end )
        note_anns = annotations[annotations['note_id'] == note_id]
        entities = [(int(row['start']), int(row['end'])) 
                   for _, row in note_anns.iterrows()]
        
        # Create BIO tags
        token_label_pairs = self.create_bio_tags(text, entities)
        
        # Split into chunks with sliding window
        stride = max_len // 2  # 50% overlap
        examples = []
        
        for i in range(0, len(token_label_pairs), stride):
            chunk_tokens = token_label_pairs[i:i + max_len]
            
            if len(chunk_tokens) < 10:  # Skip very short chunks
                continue
            
            tokens = [pair[0] for pair in chunk_tokens]
            labels = [pair[1] for pair in chunk_tokens]
            
            examples.append({
                'note_id': note_id,
                'tokens': tokens,
                'labels': labels,
                'offset': i
            })
        
        return examples
    
    def create_dataset(self, notes: pd.DataFrame, annotations: pd.DataFrame, 
                      max_len: int) -> List[Dict]:
        """Create full dataset from all notes"""
        all_examples = []
        
        print("Processing notes into BIO-tagged sequences...")
        for _, note_row in tqdm(notes.iterrows(), total=len(notes)):
            note_id = note_row['note_id']
            text = note_row['text']
            
            examples = self.process_note(note_id, text, annotations, max_len - 2)  # -2 for [CLS] and [SEP]
            all_examples.extend(examples)
        
        print(f"Created {len(all_examples)} training examples from {len(notes)} notes")
        return all_examples


class NERDataset(Dataset):
    """PyTorch Dataset for NER"""
    
    def __init__(self, examples: List[Dict], tokenizer, label2id: Dict, max_len: int):
        self.examples = examples
        self.tokenizer = tokenizer
        self.label2id = label2id
        self.max_len = max_len
    
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        example = self.examples[idx]
        tokens = example['tokens']
        labels = example['labels']
        
        # Convert tokens to ids
        token_ids = self.tokenizer.convert_tokens_to_ids(tokens)
        label_ids = [self.label2id[label] for label in labels]
        
        # Add [CLS] and [SEP]
        token_ids = [self.tokenizer.cls_token_id] + token_ids + [self.tokenizer.sep_token_id]
        label_ids = [self.label2id['O']] + label_ids + [self.label2id['O']]
        
        # Create attention mask
        attention_mask = [1] * len(token_ids)
        
        # Pad to max_len
        padding_length = self.max_len - len(token_ids)
        if padding_length > 0:
            token_ids += [self.tokenizer.pad_token_id] * padding_length
            attention_mask += [0] * padding_length
            label_ids += [self.label2id['O']] * padding_length
        else:
            # Truncate if too long
            token_ids = token_ids[:self.max_len]
            attention_mask = attention_mask[:self.max_len]
            label_ids = label_ids[:self.max_len]
        
        return {
            'input_ids': torch.tensor(token_ids, dtype=torch.long),
            'attention_mask': torch.tensor(attention_mask, dtype=torch.long),
            'labels': torch.tensor(label_ids, dtype=torch.long)
        }


class BertCRF(nn.Module):
    """BERT + CRF model for NER"""
    
    def __init__(self, bert_model_name: str, num_labels: int, dropout: float = 0.1):
        super(BertCRF, self).__init__()
        self.num_labels = num_labels
        
        # BERT encoder
        self.bert = AutoModel.from_pretrained(bert_model_name)
        self.dropout = nn.Dropout(dropout)
        
        # Linear layer to project BERT output to label space
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_labels)
        
        # CRF layer
        self.crf = CRF(num_labels, batch_first=True)
    
    def forward(self, input_ids, attention_mask, labels=None):
        # Get BERT embeddings
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        sequence_output = outputs.last_hidden_state
        sequence_output = self.dropout(sequence_output)
        
        # Project to label space
        emissions = self.classifier(sequence_output)
        
        if labels is not None:
            # Calculate CRF loss
            # Convert attention_mask to boolean for CRF
            mask = attention_mask.bool()
            loss = -self.crf(emissions, labels, mask=mask, reduction='mean')
            return loss
        else:
            # Decode best path
            mask = attention_mask.bool()
            predictions = self.crf.decode(emissions, mask=mask)
            return predictions
    
    def predict(self, input_ids, attention_mask):
        """Get predictions"""
        mask = attention_mask.bool()
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        sequence_output = self.dropout(outputs.last_hidden_state)
        emissions = self.classifier(sequence_output)
        predictions = self.crf.decode(emissions, mask=mask)
        return predictions


def train_epoch(model, dataloader, optimizer, scheduler, device, accumulation_steps, max_grad_norm):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    optimizer.zero_grad()
    
    progress_bar = tqdm(dataloader, desc="Training")
    for step, batch in enumerate(progress_bar):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        
        # Forward pass
        loss = model(input_ids, attention_mask, labels)
        loss = loss / accumulation_steps
        
        # Backward pass
        loss.backward()
        
        # Gradient accumulation
        if (step + 1) % accumulation_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
        
        total_loss += loss.item() * accumulation_steps
        progress_bar.set_postfix({'loss': total_loss / (step + 1)})
    
    return total_loss / len(dataloader)


def evaluate(model, dataloader, device, id2label):
    """Evaluate model"""
    model.eval()
    predictions = []
    true_labels = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            # Get predictions
            preds = model.predict(input_ids, attention_mask)
            
            # Convert to labels
            for pred, label, mask in zip(preds, labels, attention_mask):
                # Get valid positions (non-padded)
                valid_length = mask.sum().item()
                pred_labels = [id2label[p] for p in pred[:valid_length]]
                true_labels_seq = [id2label[l.item()] for l in label[:valid_length]]
                
                # Remove [CLS] and [SEP] tags
                pred_labels = pred_labels[1:-1]
                true_labels_seq = true_labels_seq[1:-1]
                
                predictions.append(pred_labels)
                true_labels.append(true_labels_seq)
    
    # Calculate metrics using seqeval
    precision = precision_score(true_labels, predictions)
    recall = recall_score(true_labels, predictions)
    f1 = f1_score(true_labels, predictions)
    
    print("\n" + classification_report(true_labels, predictions))
    
    return {
        'precision': precision,
        'recall': recall,
        'f1': f1
    }


def main():
    """Main training function"""
    config = Config()
    
    # Create output directory
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    
    print("="*80)
    print("Medical NER Training: Bio_ClinicalBERT + CRF")
    print("="*80)
    print(f"Device: {config.DEVICE}")
    print(f"Model: {config.MODEL_NAME}")
    print(f"Batch Size: {config.BATCH_SIZE} (effective: {config.BATCH_SIZE * config.ACCUMULATION_STEPS})")
    print(f"Epochs: {config.EPOCHS}")
    print(f"Learning Rate: {config.LEARNING_RATE}")
    print("="*80)
    
    # Load tokenizer
    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
    
    # Process data
    print("\nLoading and processing data...")
    processor = NERDataProcessor(tokenizer)
    notes, annotations = processor.load_data(config.TRAIN_NOTES, config.TRAIN_ANNOTATIONS)
    
    # Create dataset
    all_examples = processor.create_dataset(notes, annotations, config.MAX_LEN)
    
    # Create label mappings
    unique_labels = ['O', 'B-MENTION', 'I-MENTION']
    label2id = {label: i for i, label in enumerate(unique_labels)}
    id2label = {i: label for label, i in label2id.items()}
    
    print(f"\nLabels: {unique_labels}")
    print(f"Number of labels: {len(unique_labels)}")
    
    # Split data by note_id to avoid data leakage
    note_ids = notes['note_id'].unique()
    
    # Check if splits already exist (for reproducibility)
    split_dir = os.path.join(config.OUTPUT_DIR, 'splits')
    train_ids_file = os.path.join(split_dir, 'train_note_ids.txt')
    val_ids_file = os.path.join(split_dir, 'val_note_ids.txt')
    test_ids_file = os.path.join(split_dir, 'test_note_ids.txt')
    
    if os.path.exists(train_ids_file) and os.path.exists(val_ids_file) and os.path.exists(test_ids_file):
        print("\nLoading existing data split (for reproducibility)...")
        
        # Load as strings (simple and safe - note_id is always string now)
        with open(train_ids_file, 'r') as f:
            train_note_ids = set(line.strip() for line in f)
        with open(val_ids_file, 'r') as f:
            val_note_ids = set(line.strip() for line in f)
        with open(test_ids_file, 'r') as f:
            test_note_ids = set(line.strip() for line in f)
        
        print("✓ Loaded existing splits")
    else:
        print("\nCreating new data split...")
        train_note_ids_list, temp_note_ids = train_test_split(
            note_ids, test_size=(config.VAL_SPLIT + config.TEST_SPLIT), random_state=SEED
        )
        val_note_ids_list, test_note_ids_list = train_test_split(
            temp_note_ids, test_size=config.TEST_SPLIT/(config.VAL_SPLIT + config.TEST_SPLIT), 
            random_state=SEED
        )
        
        # Convert to sets for fast membership testing
        train_note_ids = set(train_note_ids_list)
        val_note_ids = set(val_note_ids_list)
        test_note_ids = set(test_note_ids_list)
        
        # Save splits for reproducibility
        os.makedirs(split_dir, exist_ok=True)
        
        with open(train_ids_file, 'w') as f:
            for nid in sorted(train_note_ids):
                f.write(nid + '\n')  # Already strings, no str() needed
        
        with open(val_ids_file, 'w') as f:
            for nid in sorted(val_note_ids):
                f.write(nid + '\n')
        
        with open(test_ids_file, 'w') as f:
            for nid in sorted(test_note_ids):
                f.write(nid + '\n')
        
        print(f"✓ Saved splits to {split_dir}")
        print(f"  - train_note_ids.txt ({len(train_note_ids)} notes)")
        print(f"  - val_note_ids.txt ({len(val_note_ids)} notes)")
        print(f"  - test_note_ids.txt ({len(test_note_ids)} notes)")
    
    # Filter examples by note_id (fast set membership: O(1) lookup)
    train_examples = [ex for ex in all_examples if ex['note_id'] in train_note_ids]
    val_examples = [ex for ex in all_examples if ex['note_id'] in val_note_ids]
    test_examples = [ex for ex in all_examples if ex['note_id'] in test_note_ids]
    
    print(f"\nData split:")
    print(f"  Train: {len(train_examples)} examples from {len(train_note_ids)} notes")
    print(f"  Val:   {len(val_examples)} examples from {len(val_note_ids)} notes")
    print(f"  Test:  {len(test_examples)} examples from {len(test_note_ids)} notes")
    
    # Create datasets
    train_dataset = NERDataset(train_examples, tokenizer, label2id, config.MAX_LEN)
    val_dataset = NERDataset(val_examples, tokenizer, label2id, config.MAX_LEN)
    test_dataset = NERDataset(test_examples, tokenizer, label2id, config.MAX_LEN)
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE)
    test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE)
    
    # Initialize model
    print("\nInitializing model...")
    model = BertCRF(config.MODEL_NAME, len(unique_labels), dropout=0.1)
    model.to(config.DEVICE)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Setup optimizer and scheduler
    optimizer = AdamW(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY
    )
    
    total_steps = len(train_loader) * config.EPOCHS // config.ACCUMULATION_STEPS
    warmup_steps = int(total_steps * config.WARMUP_RATIO)
    
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )
    
    print(f"\nTraining steps: {total_steps}")
    print(f"Warmup steps: {warmup_steps}")
    
    # Training loop
    print("\n" + "="*80)
    print("Starting Training")
    print("="*80)
    
    best_f1 = 0
    epochs_without_improvement = 0
    history = {'train_loss': [], 'val_metrics': []}
    
    for epoch in range(config.EPOCHS):
        print(f"\nEpoch {epoch + 1}/{config.EPOCHS}")
        print("-" * 80)
        
        # Train
        train_loss = train_epoch(
            model, train_loader, optimizer, scheduler, 
            config.DEVICE, config.ACCUMULATION_STEPS, config.MAX_GRAD_NORM
        )
        history['train_loss'].append(train_loss)
        
        # Evaluate on validation set
        print("\nValidation:")
        val_metrics = evaluate(model, val_loader, config.DEVICE, id2label)
        history['val_metrics'].append(val_metrics)
        
        print(f"\nEpoch {epoch + 1} Summary:")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val Precision: {val_metrics['precision']:.4f}")
        print(f"  Val Recall: {val_metrics['recall']:.4f}")
        print(f"  Val F1: {val_metrics['f1']:.4f}")
        
        # Save best model
        if val_metrics['f1'] > best_f1:
            best_f1 = val_metrics['f1']
            epochs_without_improvement = 0
            print(f"\n  ✓ New best F1! Saving model...")
            
            # Save model
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'f1': best_f1,
                'label2id': label2id,
                'id2label': id2label
            }, os.path.join(config.OUTPUT_DIR, 'best_model.pt'))
            
            # Save config
            with open(os.path.join(config.OUTPUT_DIR, 'config.json'), 'w') as f:
                json.dump({
                    'model_name': config.MODEL_NAME,
                    'max_len': config.MAX_LEN,
                    'label2id': label2id,
                    'id2label': id2label,
                    'best_f1': best_f1
                }, f, indent=2)
        else:
            epochs_without_improvement += 1
            print(f"\n  No improvement for {epochs_without_improvement} epoch(s)")
            
            # Early stopping check
            if epochs_without_improvement >= config.EARLY_STOPPING_PATIENCE:
                print(f"\n⚠ Early stopping triggered (no improvement for {config.EARLY_STOPPING_PATIENCE} epochs)")
                print(f"Best Val F1: {best_f1:.4f} at epoch {epoch + 1 - epochs_without_improvement}")
                break
    
    # Final evaluation on test set
    print("\n" + "="*80)
    print("Final Evaluation on Test Set")
    print("="*80)
    
    # Load best model
    checkpoint_path = os.path.join(config.OUTPUT_DIR, 'best_model.pt')
    checkpoint = torch.load(checkpoint_path, map_location=config.DEVICE, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])

    
    test_metrics = evaluate(model, test_loader, config.DEVICE, id2label)
    
    print(f"\nFinal Test Results:")
    print(f"  Precision: {test_metrics['precision']:.4f}")
    print(f"  Recall: {test_metrics['recall']:.4f}")
    print(f"  F1: {test_metrics['f1']:.4f}")
    
    # Save final results
    with open(os.path.join(config.OUTPUT_DIR, 'final_results.json'), 'w') as f:
        json.dump({
            'test_metrics': test_metrics,
            'best_val_f1': best_f1,
            'training_history': {
                'train_loss': history['train_loss'],
                'val_f1': [m['f1'] for m in history['val_metrics']]
            }
        }, f, indent=2)
    
    print(f"\nTraining complete! Model saved to {config.OUTPUT_DIR}")


if __name__ == "__main__":
    main()

    #usage
    #python research/scripts/mention_detection/clinical_ner/train_clinical_ner.py