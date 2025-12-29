"""
Improved inference script for Medical NER with exact char/span metrics
Converts BIO predictions → character-level spans → your original metrics
"""

import torch
import pandas as pd
import numpy as np
from transformers import AutoTokenizer
from train_clinical_ner import BertCRF
import json
import os
import argparse
from typing import List, Tuple, Dict
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')


class BIOToSpanConverter:
    """
    Converts BIO tag predictions back to character-level (start, end) spans
    Handles the critical bridge between token-level predictions and span evaluation
    """
    
    def __init__(self):
        pass
    
    def bio_tags_to_spans(self, tokens: List[str], bio_tags: List[str], 
                         offset_mapping: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        """
        Convert BIO tags to character-level spans
        
        Args:
            tokens: List of tokens from tokenizer
            bio_tags: List of BIO tags (O, B-MENTION, I-MENTION)
            offset_mapping: Character offsets for each token [(start, end), ...]
            
        Returns:
            List of (start, end) character spans
        """
        spans = []
        current_span_start = None
        current_span_end = None
        
        for i, (token, tag, (char_start, char_end)) in enumerate(zip(tokens, bio_tags, offset_mapping)):
            # Skip special tokens (they have offset (0, 0) or similar)
            if char_start == char_end:
                continue
                
            if tag.startswith('B-'):
                # Start of new entity
                # Close previous span if exists
                if current_span_start is not None:
                    spans.append((current_span_start, current_span_end))
                
                # Start new span
                current_span_start = char_start
                current_span_end = char_end
                
            elif tag.startswith('I-'):
                # Continuation of entity
                if current_span_start is not None:
                    # Extend current span
                    current_span_end = char_end
                else:
                    # Orphan I-tag (shouldn't happen with CRF, but handle it)
                    current_span_start = char_start
                    current_span_end = char_end
                    
            else:  # 'O' tag
                # End of entity
                if current_span_start is not None:
                    spans.append((current_span_start, current_span_end))
                    current_span_start = None
                    current_span_end = None
        
        # Close final span if exists
        if current_span_start is not None:
            spans.append((current_span_start, current_span_end))
        
        # Remove duplicates and sort
        spans = sorted(list(set(spans)))
        
        return spans


class CharSpanEvaluator:
    """
    Evaluates NER using your EXACT original metrics:
    - Character-level: Precision, Recall, F1, IoU
    - Span-level: Exact and Partial matching
    
    This matches your GPT evaluation format exactly
    """
    
    def __init__(self):
        pass
    
    def char_level_metrics(self, text: str, pred_spans: List[Tuple[int, int]], 
                          true_spans: List[Tuple[int, int]]) -> Dict[str, float]:
        """
        Calculate character-level metrics (your exact format)
        
        For each character in text:
        - pred_mask[i] = 1 if character i is in any predicted span
        - true_mask[i] = 1 if character i is in any ground truth span
        
        Then calculate: precision, recall, F1, IoU
        """
        if len(text) == 0:
            return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'iou': 0.0}
        
        # Create character-level masks
        pred_mask = np.zeros(len(text), dtype=bool)
        true_mask = np.zeros(len(text), dtype=bool)
        
        # Fill predicted mask
        for start, end in pred_spans:
            if start < len(text) and end <= len(text):
                pred_mask[start:end] = True
        
        # Fill ground truth mask
        for start, end in true_spans:
            if start < len(text) and end <= len(text):
                true_mask[start:end] = True
        
        # Calculate metrics
        tp = np.sum(pred_mask & true_mask)  # True positives
        fp = np.sum(pred_mask & ~true_mask)  # False positives
        fn = np.sum(~pred_mask & true_mask)  # False negatives
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
        
        return {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'iou': iou
        }
    
    def span_level_metrics(self, pred_spans: List[Tuple[int, int]], 
                          true_spans: List[Tuple[int, int]]) -> Dict[str, float]:
        """
        Calculate span-level metrics (your exact format)
        
        Exact match: (start, end) must match exactly
        Partial match: Any character overlap counts
        """
        pred_set = set(pred_spans)
        true_set = set(true_spans)
        
        # EXACT MATCH
        exact_matches = pred_set & true_set
        exact_precision = len(exact_matches) / len(pred_set) if pred_set else 0.0
        exact_recall = len(exact_matches) / len(true_set) if true_set else 0.0
        exact_f1 = (2 * exact_precision * exact_recall / (exact_precision + exact_recall) 
                   if (exact_precision + exact_recall) > 0 else 0.0)
        
        # PARTIAL MATCH (any overlap)
        partial_matches_pred = 0
        partial_matches_true = 0
        
        # Count how many predicted spans overlap with at least one true span
        for pred_start, pred_end in pred_spans:
            for true_start, true_end in true_spans:
                # Check if there's any overlap
                if not (pred_end <= true_start or pred_start >= true_end):
                    partial_matches_pred += 1
                    break
        
        # Count how many true spans overlap with at least one predicted span
        for true_start, true_end in true_spans:
            for pred_start, pred_end in pred_spans:
                if not (pred_end <= true_start or pred_start >= true_end):
                    partial_matches_true += 1
                    break
        
        partial_precision = partial_matches_pred / len(pred_spans) if pred_spans else 0.0
        partial_recall = partial_matches_true / len(true_spans) if true_spans else 0.0
        
        return {
            'exact_precision': exact_precision,
            'exact_recall': exact_recall,
            'exact_f1': exact_f1,
            'partial_precision': partial_precision,
            'partial_recall': partial_recall
        }


class NERPredictor:
    """Make predictions on clinical notes and convert to character spans"""
    
    def __init__(self, model_path: str, config_path: str, device: str = 'cuda'):
        self.device = torch.device(device if device else ('cuda' if torch.cuda.is_available() else ('mps' if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available() else 'cpu')))
        
        # Load config
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        self.model_name = config['model_name']
        self.max_len = config['max_len']
        self.label2id = config['label2id']
        self.id2label = {int(k): v for k, v in config['id2label'].items()}
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        
        # Load model
        self.model = BertCRF(self.model_name, len(self.label2id))
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        # Initialize converters
        self.span_converter = BIOToSpanConverter()
        
        print(f"✓ Model loaded from {model_path}")
        print(f"✓ Device: {self.device}")
    
    def predict_note(self, text: str, return_bio_tags: bool = False) -> List[Tuple[int, int]]:
        """
        Predict entities in a clinical note
        
        Args:
            text: Clinical note text
            return_bio_tags: If True, also return intermediate BIO tags for debugging
            
        Returns:
            List of (start, end) character spans
            If return_bio_tags=True: (spans, tokens, bio_tags, offsets)
        """
        # Tokenize entire text with offsets
        encoding = self.tokenizer(
            text,
            return_offsets_mapping=True,
            add_special_tokens=False,
            truncation=False
        )
        
        tokens = self.tokenizer.convert_ids_to_tokens(encoding['input_ids'])
        token_ids = encoding['input_ids']
        offset_mapping = encoding['offset_mapping']
        
        # Initialize predictions for each token
        token_predictions = ['O'] * len(tokens)
        token_vote_counts = [0] * len(tokens)
        
        # Process in chunks with sliding window
        chunk_size = self.max_len - 2  # -2 for [CLS] and [SEP]
        stride = chunk_size // 2  # 50% overlap
        
        for start_idx in range(0, len(tokens), stride):
            end_idx = min(start_idx + chunk_size, len(tokens))
            
            if end_idx - start_idx < 10:  # Skip very short chunks
                break
            
            # Prepare chunk
            chunk_token_ids = ([self.tokenizer.cls_token_id] + 
                              token_ids[start_idx:end_idx] + 
                              [self.tokenizer.sep_token_id])
            attention_mask = [1] * len(chunk_token_ids)
            
            # Pad to max_len
            padding_length = self.max_len - len(chunk_token_ids)
            if padding_length > 0:
                chunk_token_ids += [self.tokenizer.pad_token_id] * padding_length
                attention_mask += [0] * padding_length
            else:
                # Truncate if needed (shouldn't happen with proper chunking)
                chunk_token_ids = chunk_token_ids[:self.max_len]
                attention_mask = attention_mask[:self.max_len]
            
            # Convert to tensors
            input_ids = torch.tensor([chunk_token_ids], dtype=torch.long).to(self.device)
            attention_mask_tensor = torch.tensor([attention_mask], dtype=torch.long).to(self.device)
            
            # Predict
            with torch.no_grad():
                predictions = self.model.predict(input_ids, attention_mask_tensor)
            
            # Extract predictions (remove [CLS] and [SEP])
            chunk_preds = predictions[0][1:end_idx-start_idx+1]
            
            # Aggregate predictions using voting
            for i, pred_id in enumerate(chunk_preds):
                token_idx = start_idx + i
                if token_idx < len(tokens):
                    pred_label = self.id2label[pred_id]
                    
                    # Voting strategy: B-tags have priority, then I-tags, then O
                    if token_vote_counts[token_idx] == 0:
                        token_predictions[token_idx] = pred_label
                    else:
                        # Update if this prediction is "stronger"
                        current = token_predictions[token_idx]
                        if pred_label.startswith('B-'):
                            token_predictions[token_idx] = pred_label
                        elif pred_label.startswith('I-') and not current.startswith('B-'):
                            token_predictions[token_idx] = pred_label
                    
                    token_vote_counts[token_idx] += 1
            
            # Break if we've covered all tokens
            if end_idx >= len(tokens):
                break
        
        # Convert BIO tags to character-level spans
        spans = self.span_converter.bio_tags_to_spans(tokens, token_predictions, offset_mapping)
        
        if return_bio_tags:
            return spans, tokens, token_predictions, offset_mapping
        else:
            return spans


def evaluate_on_test_set(predictor: NERPredictor, notes_df: pd.DataFrame, 
                         annotations_df: pd.DataFrame, verbose: bool = True,
                         save_predictions: bool = True, output_dir: str = 'research/results/finetuned-ner'):
    """
    Evaluate model on test set with YOUR EXACT METRICS
    Output format matches your GPT evaluation exactly
    Optionally saves predictions to Excel
    """
    
    evaluator = CharSpanEvaluator()
    
    # Store metrics per note
    char_metrics_per_note = []
    span_metrics_per_note = []
    
    # Global counts
    total_ground_truth = 0
    total_predicted = 0
    
    # Store all predictions for Excel export
    all_predictions = []
    
    if verbose:
        print("Evaluating on test notes...")
    
    for _, note_row in tqdm(notes_df.iterrows(), total=len(notes_df), disable=not verbose):
        note_id = note_row['note_id']
        text = note_row['text']
        
        # Get ground truth spans
        note_anns = annotations_df[annotations_df['note_id'] == note_id]
        true_spans = [(int(row['start']), int(row['end'])) for _, row in note_anns.iterrows()]
        
        # Get predictions
        pred_spans = predictor.predict_note(text)
        
        # Store predictions with text for Excel export
        for start, end in pred_spans:
            entity_text = text[start:end] if start < len(text) and end <= len(text) else ""
            all_predictions.append({
                'note_id': note_id,
                'start': start,
                'end': end,
                'text': entity_text
            })
        
        # Update counts
        total_ground_truth += len(true_spans)
        total_predicted += len(pred_spans)
        
        # Calculate metrics for this note
        if len(text) > 0:
            char_metrics = evaluator.char_level_metrics(text, pred_spans, true_spans)
            char_metrics_per_note.append(char_metrics)
        
        if len(true_spans) > 0 or len(pred_spans) > 0:
            span_metrics = evaluator.span_level_metrics(pred_spans, true_spans)
            span_metrics_per_note.append(span_metrics)
    
    # Save predictions to Excel
    if save_predictions and len(all_predictions) > 0:
        predictions_df = pd.DataFrame(all_predictions)
        output_file = os.path.join(output_dir, 'predictions.xlsx')
        predictions_df.to_excel(output_file, index=False)
        print(f"\n✓ Saved predictions to {output_file}")
        print(f"  Columns: note_id, start, end, text")
        print(f"  Total predictions: {len(predictions_df)}")
    
    # Average metrics across notes (YOUR EXACT FORMAT)
    char_results = {
        'precision': np.mean([m['precision'] for m in char_metrics_per_note]),
        'recall': np.mean([m['recall'] for m in char_metrics_per_note]),
        'f1': np.mean([m['f1'] for m in char_metrics_per_note]),
        'iou': np.mean([m['iou'] for m in char_metrics_per_note])
    }
    
    span_results = {
        'exact_precision': np.mean([m['exact_precision'] for m in span_metrics_per_note]),
        'exact_recall': np.mean([m['exact_recall'] for m in span_metrics_per_note]),
        'exact_f1': np.mean([m['exact_f1'] for m in span_metrics_per_note]),
        'partial_precision': np.mean([m['partial_precision'] for m in span_metrics_per_note]),
        'partial_recall': np.mean([m['partial_recall'] for m in span_metrics_per_note])
    }
    
    # Print in YOUR EXACT FORMAT
    print("\n" + "="*50)
    print(f"Notes: {len(notes_df)}")
    print(f"Ground truth entities: {total_ground_truth}")
    print(f"Predicted entities: {total_predicted}")
    print()
    print("--- Character-Level (averaged across notes) ---")
    print(f"  Precision: {char_results['precision']:.4f}")
    print(f"  Recall:    {char_results['recall']:.4f}")
    print(f"  F1:        {char_results['f1']:.4f}")
    print(f"  IoU:       {char_results['iou']:.4f}")
    print()
    print("--- Span-Level (averaged across notes) ---")
    print(f"  Exact Precision: {span_results['exact_precision']:.4f}")
    print(f"  Exact Recall:    {span_results['exact_recall']:.4f}")
    print(f"  Exact F1:        {span_results['exact_f1']:.4f}")
    print(f"  Partial Prec:    {span_results['partial_precision']:.4f}")
    print(f"  Partial Recall:  {span_results['partial_recall']:.4f}")
    print("="*50)
    
    return char_results, span_results, {
        'total_notes': len(notes_df),
        'total_ground_truth': total_ground_truth,
        'total_predicted': total_predicted
    }


def analyze_predictions(predictor: NERPredictor, note_text: str, note_id: str,
                       true_spans: List[Tuple[int, int]] = None):
    """
    Detailed analysis of predictions vs ground truth
    Shows where the model succeeds and fails
    """
    print(f"\n{'='*80}")
    print(f"Note: {note_id}")
    print(f"Text length: {len(note_text)} characters")
    print(f"{'='*80}")
    
    # Get predictions with intermediate BIO tags
    pred_spans, tokens, bio_tags, offsets = predictor.predict_note(note_text, return_bio_tags=True)
    
    print(f"\nPredicted {len(pred_spans)} entities")
    
    if true_spans:
        print(f"Ground truth: {len(true_spans)} entities")
        
        # Calculate metrics
        evaluator = CharSpanEvaluator()
        char_metrics = evaluator.char_level_metrics(note_text, pred_spans, true_spans)
        span_metrics = evaluator.span_level_metrics(pred_spans, true_spans)
        
        print(f"\nCharacter-level F1: {char_metrics['f1']:.3f}")
        print(f"Span-level Exact F1: {span_metrics['exact_f1']:.3f}")
        
        # Show exact matches
        pred_set = set(pred_spans)
        true_set = set(true_spans)
        exact_matches = pred_set & true_set
        
        print(f"\n{'='*80}")
        print(f"EXACT MATCHES: {len(exact_matches)}/{len(true_set)} ({100*len(exact_matches)/len(true_set):.1f}%)")
        print(f"{'='*80}")
        
        for start, end in sorted(exact_matches)[:10]:
            entity_text = note_text[start:end]
            print(f"  [{start:5d}:{end:5d}] '{entity_text}'")
        
        # Show false positives (predicted but not in ground truth)
        false_positives = pred_set - true_set
        if false_positives:
            print(f"\n{'='*80}")
            print(f"FALSE POSITIVES: {len(false_positives)}")
            print(f"{'='*80}")
            for start, end in sorted(false_positives)[:10]:
                entity_text = note_text[start:end]
                print(f"  [{start:5d}:{end:5d}] '{entity_text}'")
        
        # Show false negatives (in ground truth but not predicted)
        false_negatives = true_set - pred_set
        if false_negatives:
            print(f"\n{'='*80}")
            print(f"FALSE NEGATIVES (MISSED): {len(false_negatives)}")
            print(f"{'='*80}")
            for start, end in sorted(false_negatives)[:10]:
                entity_text = note_text[start:end]
                print(f"  [{start:5d}:{end:5d}] '{entity_text}'")
    
    else:
        # Just show predictions
        print(f"\nFirst 20 predictions:")
        for i, (start, end) in enumerate(pred_spans[:20], 1):
            entity_text = note_text[start:end]
            print(f"  {i:2d}. [{start:5d}:{end:5d}] '{entity_text}'")


def main():
    
    parser = argparse.ArgumentParser(
        description='Medical NER Inference'
    )

    parser.add_argument(
        '--model_path', type=str,
        default='research/models/clinical_ner_biocl_bert_crf/best_model.pt'
    )

    parser.add_argument(
        '--config_path', type=str,
        default='research/models/clinical_ner_biocl_bert_crf/config.json'
    )

    parser.add_argument(
        '--notes_path', type=str,
        default='research/data/mimic-iv_notes_training_set.csv'
    )

    parser.add_argument(
        '--annotations_path', type=str,
        default='research/data/train_annotations.csv'
    )

    parser.add_argument(
        '--mode', type=str, choices=['evaluate', 'analyze'], 
        default='evaluate'
    )

    parser.add_argument(
        '--split_dir', type=str,
        default='research/models/clinical_ner_biocl_bert_crf/splits'
    )

    parser.add_argument(
        '--use_test_split', action='store_true'
    )
    
    args = parser.parse_args()

    
    # Initialize predictor
    print("Loading model...")
    predictor = NERPredictor(args.model_path, args.config_path)
    
    # Load data
    notes_df = pd.read_csv(args.notes_path)
    annotations_df = pd.read_csv(args.annotations_path)
    
    # Force note_id to string (consistent with training)
    notes_df['note_id'] = notes_df['note_id'].astype(str)
    annotations_df['note_id'] = annotations_df['note_id'].astype(str)
    
    if args.mode == 'evaluate':
        # Load test split if requested (for reproducibility)
        if args.use_test_split:
            test_ids_file = os.path.join(args.split_dir, 'test_note_ids.txt')
            if os.path.exists(test_ids_file):
                print(f"\nLoading test split from {test_ids_file}")
                
                # Load as strings (simple - note_id is always string)
                with open(test_ids_file, 'r') as f:
                    test_note_ids = set(line.strip() for line in f)
                
                notes_df = notes_df[notes_df['note_id'].isin(test_note_ids)]
                annotations_df = annotations_df[annotations_df['note_id'].isin(test_note_ids)]
                print(f"✓ Filtered to {len(notes_df)} test notes (same split as training)")
            else:
                print(f"⚠ Test split file not found: {test_ids_file}")
                print("  Evaluating on all notes")
        
        # Evaluate with your exact metrics
        evaluate_on_test_set(predictor, notes_df, annotations_df)
    
    else:  # analyze mode
        # Analyze first note in detail
        sample_note = notes_df.iloc[0]
        note_id = sample_note['note_id']
        text = sample_note['text']
        
        true_spans = [(int(row['start']), int(row['end'])) 
                     for _, row in annotations_df[annotations_df['note_id'] == note_id].iterrows()]
        
        analyze_predictions(predictor, text, note_id, true_spans)


if __name__ == "__main__":
    main()