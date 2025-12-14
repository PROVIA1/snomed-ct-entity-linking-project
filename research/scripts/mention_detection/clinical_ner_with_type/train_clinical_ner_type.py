"""
Training script for Bio_ClinicalBERT + CRF 
"""

import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from torch.optim import AdamW
from torchcrf import CRF
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import json
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
from typing import List, Dict, Tuple
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

SEED = 42

def set_seed(seed):
    """Complete reproducibility - all random sources"""
    random.seed(seed)  # Python random
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

set_seed(SEED)

class Config:
    MODEL_NAME = "emilyalsentzer/Bio_ClinicalBERT"
    MAX_LEN = 512
    BATCH_SIZE = 8
    ACCUMULATION_STEPS = 4
    EPOCHS = 15
    LEARNING_RATE = 3e-5
    WARMUP_RATIO = 0.1
    WEIGHT_DECAY = 0.01
    MAX_GRAD_NORM = 1.0
    EARLY_STOPPING_PATIENCE = 3
    STRIDE = 128
    TRAIN_ANNOTATIONS = "research/data/train_annotations_with_types.csv"
    TRAIN_NOTES = "research/data/mimic-iv_notes_training_set.csv"
    OUTPUT_DIR = "research/models/clinical_ner_type"
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    VAL_SPLIT = 0.15
    TEST_SPLIT = 0.15

class NERDataProcessor:
    def __init__(self, tokenizer, max_len: int, stride: int):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.stride = stride
        
    def load_data(self, notes_path: str, annotations_path: str) -> Tuple[pd.DataFrame, Dict]:
        notes = pd.read_csv(notes_path)
        annotations = pd.read_csv(annotations_path)
        
        notes['note_id'] = notes['note_id'].astype(str)
        annotations['note_id'] = annotations['note_id'].astype(str)
        
        annotations = annotations.dropna(subset=['graph_type'])
        
        # Pre-group annotations by note_id
        annotations_by_note = defaultdict(list)
        for _, row in annotations.iterrows():
            note_id = str(row['note_id'])
            annotations_by_note[note_id].append({
                'start': int(row['start']),
                'end': int(row['end']),
                'type': str(row['graph_type'])
            })
        
        for note_id in annotations_by_note:
            annotations_by_note[note_id].sort(key=lambda x: x['start'])
        
        return notes, dict(annotations_by_note)
    
    def align_labels_with_tokens(self, entities: List[Dict], offset_mapping: List[Tuple[int, int]]) -> List[str]:
        """
        Align entity labels with tokens - use ANY overlap for maximum recall
        CRF will learn proper boundaries
        """
        labels = ['O'] * len(offset_mapping)
        
        for entity in entities:
            entity_start = entity['start']
            entity_end = entity['end']
            entity_type = entity['type']
            
            first_token_found = False
            
            for token_idx, (token_start, token_end) in enumerate(offset_mapping):
                # Skip special tokens (offset = (0, 0))
                if token_start == token_end:
                    continue
                
                # Check if token overlaps entity (ANY overlap)
                if token_start < entity_end and token_end > entity_start:
                    if not first_token_found:
                        labels[token_idx] = f'B-{entity_type}'
                        first_token_found = True
                    else:
                        labels[token_idx] = f'I-{entity_type}'
        
        return labels
    
    def repair_bio_sequence(self, labels: List[str]) -> List[str]:
        """Fix illegal BIO sequences"""
        repaired = []
        prev_label = 'O'
        
        for label in labels:
            if label == 'O':
                repaired.append(label)
                prev_label = label
            elif '-' in label:
                prefix, entity_type = label.split('-', 1)
                
                if prefix == 'B':
                    repaired.append(label)
                    prev_label = label
                elif prefix == 'I':
                    if prev_label == 'O':
                        repaired.append(f'B-{entity_type}')
                        prev_label = f'B-{entity_type}'
                    elif prev_label.startswith(('B-', 'I-')):
                        prev_type = prev_label.split('-', 1)[1]
                        if prev_type == entity_type:
                            repaired.append(label)
                            prev_label = label
                        else:
                            repaired.append(f'B-{entity_type}')
                            prev_label = f'B-{entity_type}'
                    else:
                        repaired.append(f'B-{entity_type}')
                        prev_label = f'B-{entity_type}'
                else:
                    repaired.append(label)
                    prev_label = label
            else:
                repaired.append(label)
                prev_label = label
        
        return repaired
    
    def process_note(self, note_id: str, text: str, entities: List[Dict]) -> List[Dict]:
        """Process note with tokenizer overflow - everything in original coordinates"""
        encoding = self.tokenizer(
            text,
            max_length=self.max_len,
            stride=self.stride,
            truncation=True,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding=False
        )
        
        examples = []
        num_chunks = len(encoding['input_ids'])
        
        for chunk_idx in range(num_chunks):
            chunk_input_ids = encoding['input_ids'][chunk_idx]
            chunk_offset_mapping = encoding['offset_mapping'][chunk_idx]
            
            # Get chunk character range
            chunk_start = chunk_end = None
            for start, end in chunk_offset_mapping:
                if start != end:
                    if chunk_start is None:
                        chunk_start = start
                    chunk_end = end
            
            if chunk_start is None:
                continue
            
            # Filter entities overlapping this chunk
            chunk_entities = [
                e for e in entities 
                if e['start'] < chunk_end and e['end'] > chunk_start
            ]
            
            # Align labels (all in original coordinates)
            labels = self.align_labels_with_tokens(chunk_entities, chunk_offset_mapping)
            labels = self.repair_bio_sequence(labels)
            
            tokens = self.tokenizer.convert_ids_to_tokens(chunk_input_ids)
            
            # Verify lengths match
            assert len(tokens) == len(labels) == len(chunk_input_ids), \
                f"Length mismatch: tokens={len(tokens)}, labels={len(labels)}, ids={len(chunk_input_ids)}"
            
            # Skip very short chunks
            if sum(1 for t in tokens if not t.startswith('[')) < 10:
                continue
            
            examples.append({
                'note_id': note_id,
                'tokens': tokens,
                'labels': labels
            })
        
        return examples
    
    def create_dataset(self, notes: pd.DataFrame, annotations_by_note: Dict) -> List[Dict]:
        all_examples = []
        
        for _, note_row in tqdm(notes.iterrows(), total=len(notes), desc="Processing notes"):
            note_id = str(note_row['note_id'])
            text = note_row['text']
            entities = annotations_by_note.get(note_id, [])
            examples = self.process_note(note_id, text, entities)
            all_examples.extend(examples)
        
        return all_examples

class NERDataset(Dataset):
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
        
        # Verify input lengths match
        assert len(tokens) == len(labels), f"Token/label mismatch: {len(tokens)} vs {len(labels)}"
        
        token_ids = self.tokenizer.convert_tokens_to_ids(tokens)
        label_ids = [self.label2id[label] for label in labels]
        
        # Create attention mask
        attention_mask = [1] * len(token_ids)
        
        # Pad or truncate to max_len
        current_len = len(token_ids)
        if current_len < self.max_len:
            # Pad
            pad_len = self.max_len - current_len
            token_ids = token_ids + [self.tokenizer.pad_token_id] * pad_len
            attention_mask = attention_mask + [0] * pad_len
            label_ids = label_ids + [self.label2id['O']] * pad_len
        else:
            # Truncate
            token_ids = token_ids[:self.max_len]
            attention_mask = attention_mask[:self.max_len]
            label_ids = label_ids[:self.max_len]
        
        # Final verification
        assert len(token_ids) == len(attention_mask) == len(label_ids) == self.max_len, \
            f"Output length mismatch: ids={len(token_ids)}, mask={len(attention_mask)}, labels={len(label_ids)}"
        
        return {
            'input_ids': torch.tensor(token_ids, dtype=torch.long),
            'attention_mask': torch.tensor(attention_mask, dtype=torch.long),
            'labels': torch.tensor(label_ids, dtype=torch.long)
        }

class BertCRF(nn.Module):
    def __init__(self, bert_model_name: str, num_labels: int, dropout: float = 0.1):
        super(BertCRF, self).__init__()
        self.num_labels = num_labels
        self.bert = AutoModel.from_pretrained(bert_model_name)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_labels)
        self.crf = CRF(num_labels, batch_first=True)
    
    def forward(self, input_ids, attention_mask, labels=None):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        sequence_output = self.dropout(outputs.last_hidden_state)
        emissions = self.classifier(sequence_output)
        
        if labels is not None:
            # Create mask that excludes padding AND special tokens (CLS/SEP)
            # attention_mask handles padding (0 = pad, 1 = real token)
            # We need to additionally mask CLS (position 0) and SEP (last non-pad position)
            
            mask = attention_mask.bool().clone()
            batch_size, seq_len = mask.shape
            
            # Mask out CLS token (position 0)
            mask[:, 0] = False
            
            # Mask out SEP token (last position before padding)
            for i in range(batch_size):
                # Find last non-pad position (where attention_mask == 1)
                non_pad_positions = (attention_mask[i] == 1).nonzero(as_tuple=True)[0]
                if len(non_pad_positions) > 0:
                    last_pos = non_pad_positions[-1].item()
                    mask[i, last_pos] = False  # Mask SEP
            
            # CRF loss with proper masking
            loss = -self.crf(emissions, labels, mask=mask, reduction='mean')
            return loss
        else:
            # For inference, use full attention mask
            mask = attention_mask.bool()
            predictions = self.crf.decode(emissions, mask=mask)
            return predictions
    
    def predict(self, input_ids, attention_mask):
        mask = attention_mask.bool()
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        sequence_output = self.dropout(outputs.last_hidden_state)
        emissions = self.classifier(sequence_output)
        predictions = self.crf.decode(emissions, mask=mask)
        return predictions

def train_epoch(model, dataloader, optimizer, scheduler, device, accumulation_steps, max_grad_norm):
    model.train()
    total_loss = 0
    optimizer.zero_grad()
    
    for step, batch in enumerate(tqdm(dataloader, desc="Training")):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        
        loss = model(input_ids, attention_mask, labels)
        loss = loss / accumulation_steps
        loss.backward()
        
        if (step + 1) % accumulation_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
        
        total_loss += loss.item() * accumulation_steps
    
    return total_loss / len(dataloader)

def evaluate(model, dataloader, device, id2label, tokenizer):
    """Evaluate - exclude special tokens and padding from metrics"""
    model.eval()
    predictions = []
    true_labels = []
    
    special_tokens = {tokenizer.cls_token, tokenizer.sep_token, tokenizer.pad_token}
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            preds = model.predict(input_ids, attention_mask)
            
            for pred, label, mask, input_id_seq in zip(preds, labels, attention_mask, input_ids):
                tokens = tokenizer.convert_ids_to_tokens(input_id_seq.cpu().tolist())
                
                pred_filtered = []
                label_filtered = []
                
                for token, p, l, m in zip(tokens, pred, label, mask):
                    # Skip padding
                    if m.item() == 0:
                        continue
                    # Skip special tokens
                    if token in special_tokens:
                        continue
                    
                    pred_filtered.append(id2label[p])
                    label_filtered.append(id2label[l.item()])
                
                if pred_filtered:
                    predictions.append(pred_filtered)
                    true_labels.append(label_filtered)
    
    precision = precision_score(true_labels, predictions)
    recall = recall_score(true_labels, predictions)
    f1 = f1_score(true_labels, predictions)
    
    print("\n" + classification_report(true_labels, predictions))
    
    return {'precision': precision, 'recall': recall, 'f1': f1}

def main():
    config = Config()
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
    processor = NERDataProcessor(tokenizer, config.MAX_LEN, config.STRIDE)
    
    notes, annotations_by_note = processor.load_data(config.TRAIN_NOTES, config.TRAIN_ANNOTATIONS)
    all_examples = processor.create_dataset(notes, annotations_by_note)
    
    # Extract unique labels
    all_labels = set()
    for example in all_examples:
        all_labels.update(example['labels'])
    
    unique_labels = ['O'] + sorted([l for l in all_labels if l.startswith('B-')]) + \
                    sorted([l for l in all_labels if l.startswith('I-')])
    
    label2id = {label: i for i, label in enumerate(unique_labels)}
    id2label = {i: label for label, i in label2id.items()}
    
    # Data splitting
    note_ids = notes['note_id'].unique()
    split_dir = os.path.join(config.OUTPUT_DIR, 'splits')
    
    if os.path.exists(os.path.join(split_dir, 'train_note_ids.txt')):
        with open(os.path.join(split_dir, 'train_note_ids.txt'), 'r') as f:
            train_note_ids = set(line.strip() for line in f)
        with open(os.path.join(split_dir, 'val_note_ids.txt'), 'r') as f:
            val_note_ids = set(line.strip() for line in f)
        with open(os.path.join(split_dir, 'test_note_ids.txt'), 'r') as f:
            test_note_ids = set(line.strip() for line in f)
    else:
        set_seed(SEED)
        train_ids, temp_ids = train_test_split(note_ids, test_size=config.VAL_SPLIT + config.TEST_SPLIT, random_state=SEED)
        val_ids, test_ids = train_test_split(temp_ids, test_size=config.TEST_SPLIT / (config.VAL_SPLIT + config.TEST_SPLIT), random_state=SEED)
        
        train_note_ids, val_note_ids, test_note_ids = set(train_ids), set(val_ids), set(test_ids)
        
        os.makedirs(split_dir, exist_ok=True)
        for ids, filename in [(train_note_ids, 'train'), (val_note_ids, 'val'), (test_note_ids, 'test')]:
            with open(os.path.join(split_dir, f'{filename}_note_ids.txt'), 'w') as f:
                for nid in sorted(ids):
                    f.write(nid + '\n')
    
    # Filter examples
    train_ex = [ex for ex in all_examples if ex['note_id'] in train_note_ids]
    val_ex = [ex for ex in all_examples if ex['note_id'] in val_note_ids]
    test_ex = [ex for ex in all_examples if ex['note_id'] in test_note_ids]
    
    # Create datasets
    train_dataset = NERDataset(train_ex, tokenizer, label2id, config.MAX_LEN)
    val_dataset = NERDataset(val_ex, tokenizer, label2id, config.MAX_LEN)
    test_dataset = NERDataset(test_ex, tokenizer, label2id, config.MAX_LEN)
    
    # Shared generator and worker init for reproducibility
    def worker_init_fn(worker_id):
        np.random.seed(SEED + worker_id)
        random.seed(SEED + worker_id)
    
    g = torch.Generator()
    g.manual_seed(SEED)
    
    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, 
                              worker_init_fn=worker_init_fn, generator=g)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False,
                           worker_init_fn=worker_init_fn)
    test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE, shuffle=False,
                            worker_init_fn=worker_init_fn)
    
    # Model
    model = BertCRF(config.MODEL_NAME, len(unique_labels), dropout=0.1).to(config.DEVICE)
    
    optimizer = AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    total_steps = len(train_loader) * config.EPOCHS // config.ACCUMULATION_STEPS
    warmup_steps = int(total_steps * config.WARMUP_RATIO)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    
    # Training loop
    best_f1 = 0
    patience_counter = 0
    
    for epoch in range(config.EPOCHS):
        print(f"\n{'='*80}\nEpoch {epoch + 1}/{config.EPOCHS}\n{'='*80}")
        
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, config.DEVICE, 
                                config.ACCUMULATION_STEPS, config.MAX_GRAD_NORM)
        val_metrics = evaluate(model, val_loader, config.DEVICE, id2label, tokenizer)
        
        print(f"Train Loss: {train_loss:.4f} | Val F1: {val_metrics['f1']:.4f}")
        
        if val_metrics['f1'] > best_f1:
            best_f1 = val_metrics['f1']
            patience_counter = 0
            
            torch.save({
                'model_state_dict': model.state_dict(),
                'label2id': label2id,
                'id2label': id2label
            }, os.path.join(config.OUTPUT_DIR, 'best_model.pt'))
            
            with open(os.path.join(config.OUTPUT_DIR, 'config.json'), 'w') as f:
                json.dump({'model_name': config.MODEL_NAME, 'max_len': config.MAX_LEN, 
                          'label2id': label2id, 'id2label': {int(k): v for k, v in id2label.items()}}, f)
        else:
            patience_counter += 1
            if patience_counter >= config.EARLY_STOPPING_PATIENCE:
                print("Early stopping")
                break
    
    # Test evaluation
    checkpoint = torch.load(os.path.join(config.OUTPUT_DIR, 'best_model.pt'), weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    test_metrics = evaluate(model, test_loader, config.DEVICE, id2label, tokenizer)
    print(f"\nTest F1: {test_metrics['f1']:.4f}")

if __name__ == "__main__":
    main()