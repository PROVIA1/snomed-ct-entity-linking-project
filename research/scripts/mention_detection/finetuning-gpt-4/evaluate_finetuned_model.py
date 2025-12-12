"""
Evaluation Script for Fine-tuned Clinical NER Model

Evaluates on the held-out validation notes (by note_id) to prevent data leakage.
"""

import os
import re
import json
import argparse
from typing import List, Dict, Set, Tuple
from pathlib import Path

try:
    from load_data import load_mimic_notes, load_train_annotations
    HAS_LOAD_DATA = True
except ImportError:
    HAS_LOAD_DATA = False
    import pandas as pd

from openai import OpenAI


SYSTEM_PROMPT_INLINE = """You are a clinical named entity recognition system. Identify and mark ALL clinical entities in the text.

Clinical entities include:
- Clinical findings (diseases, disorders, symptoms, signs)
- Procedures (surgeries, treatments, diagnostic tests)
- Body structures (anatomical locations, organs, body parts)

Mark each entity with double square brackets: [[entity]]

Guidelines:
- Mark entities exactly as they appear (preserve spelling/case)
- Mark ALL instances, even if repeated
- Return only the marked text, no explanation"""

SYSTEM_PROMPT_JSON = """You are a clinical named entity recognition system. Extract ALL clinical entities from the text as a JSON array.

Clinical entities include:
- Clinical findings (diseases, disorders, symptoms, signs)
- Procedures (surgeries, treatments, diagnostic tests)
- Body structures (anatomical locations, organs, body parts)

Return a JSON array where each element has:
- "entity": exact text as it appears
- "start": character start position (0-indexed)
- "end": character end position (exclusive)

Return ONLY the JSON array, no other text."""



def load_data(notes_path: str, annotations_path: str):
    if HAS_LOAD_DATA:
        data_dir = str(Path(notes_path).parent)
        return load_mimic_notes(data_dir), load_train_annotations(data_dir)
    import pandas as pd
    return pd.read_csv(notes_path), pd.read_csv(annotations_path)


def load_note_ids(filepath: str) -> Set[str]:
    """Load note IDs from text file (as strings for consistent comparison)."""
    with open(filepath, 'r') as f:
        return {line.strip() for line in f if line.strip()}


# ============== Parsing Model Output ==============

def parse_inline_output(original_text: str, marked_text: str) -> List[Dict]:
    """
    Parse inline marked output [[entity]] to extract spans.
    
    Handles:
    - Nested brackets (takes innermost)
    - Entity text not found in original (skips gracefully)
    - Duplicate entities (tracks used positions)
    """
    entities = []
    
    # Use non-greedy match for innermost brackets
    # Also handle potential escaped or malformed brackets
    pattern = r'\[\[([^\[\]]+)\]\]'
    matches = list(re.finditer(pattern, marked_text))
    
    if not matches:
        return []
    
    used_positions: Set[Tuple[int, int]] = set()
    
    for match in matches:
        entity_text = match.group(1).strip()
        if not entity_text:
            continue
        
        # Find all occurrences in original text (case-sensitive first)
        candidates = []
        search_start = 0
        while True:
            pos = original_text.find(entity_text, search_start)
            if pos == -1:
                break
            candidates.append((pos, pos + len(entity_text)))
            search_start = pos + 1
        
        # Fallback: case-insensitive search
        if not candidates:
            search_start = 0
            entity_lower = entity_text.lower()
            text_lower = original_text.lower()
            while True:
                pos = text_lower.find(entity_lower, search_start)
                if pos == -1:
                    break
                candidates.append((pos, pos + len(entity_text)))
                search_start = pos + 1
        
        # Pick first unused position
        for start, end in candidates:
            if (start, end) not in used_positions:
                # Verify bounds
                if 0 <= start < end <= len(original_text):
                    entities.append({
                        'text': original_text[start:end],
                        'start': start,
                        'end': end
                    })
                    used_positions.add((start, end))
                break
    
    return sorted(entities, key=lambda x: x['start'])


def parse_json_output(original_text: str, json_text: str) -> List[Dict]:
    """
    Parse JSON output: [{"entity": ..., "start": ..., "end": ...}, ...]
    into a list of spans with validated bounds.
    """
    try:
        data = json.loads(json_text)
    except Exception as e:
        print(f"  JSON parse error: {e}")
        return []

    entities = []
    for item in data:
        try:
            start = int(item["start"])
            end = int(item["end"])
            if 0 <= start < end <= len(original_text):
                entities.append({
                    "text": original_text[start:end],
                    "start": start,
                    "end": end,
                })
        except (KeyError, ValueError, TypeError):
            continue

    return sorted(entities, key=lambda x: x["start"])



# ============== Evaluation Metrics ==============

def char_level_metrics(pred_entities: List[Dict], true_entities: List[Dict]) -> Dict:
    """Calculate character-level precision, recall, F1, and IoU."""
    pred_chars = set()
    for e in pred_entities:
        pred_chars.update(range(e['start'], e['end']))
    
    true_chars = set()
    for e in true_entities:
        true_chars.update(range(e['start'], e['end']))
    
    if not pred_chars and not true_chars:
        return {'precision': 1.0, 'recall': 1.0, 'f1': 1.0, 'iou': 1.0}
    
    intersection = len(pred_chars & true_chars)
    union = len(pred_chars | true_chars)
    
    precision = intersection / len(pred_chars) if pred_chars else 0.0
    recall = intersection / len(true_chars) if true_chars else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    iou = intersection / union if union > 0 else 0.0
    
    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'iou': iou,
        'pred_chars': len(pred_chars),
        'true_chars': len(true_chars)
    }


def span_level_metrics(pred_entities: List[Dict], true_entities: List[Dict]) -> Dict:
    """Calculate span-level exact and partial match metrics."""
    pred_spans = {(e['start'], e['end']) for e in pred_entities}
    true_spans = {(e['start'], e['end']) for e in true_entities}
    
    exact_matches = len(pred_spans & true_spans)
    
    partial_matches = 0
    for ps, pe in pred_spans:
        for ts, te in true_spans:
            if ps < te and pe > ts:
                partial_matches += 1
                break
    
    precision_exact = exact_matches / len(pred_spans) if pred_spans else 0.0
    recall_exact = exact_matches / len(true_spans) if true_spans else 0.0
    f1_exact = 2 * precision_exact * recall_exact / (precision_exact + recall_exact) if (precision_exact + recall_exact) > 0 else 0.0
    
    return {
        'exact_precision': precision_exact,
        'exact_recall': recall_exact,
        'exact_f1': f1_exact,
        'partial_precision': partial_matches / len(pred_spans) if pred_spans else 0.0,
        'partial_recall': partial_matches / len(true_spans) if true_spans else 0.0,
        'num_pred': len(pred_spans),
        'num_true': len(true_spans)
    }


# ============== Model Inference ==============

class ClinicalNERModel:
    def __init__(self, model_id: str, api_key: str = None, output_format: str = "inline"):
        key = api_key or os.environ.get('OPENAI_API_KEY')
        if not key:
            raise ValueError("OpenAI API key required. Set OPENAI_API_KEY or pass api_key.")
        self.model_id = model_id
        self.client = OpenAI(api_key=key)
        self.output_format = output_format
    
    def predict(self, text: str) -> List[Dict]:
        """Run inference on a single text."""
        system_prompt = SYSTEM_PROMPT_JSON if self.output_format == "json" else SYSTEM_PROMPT_INLINE
        try:
            response = self.client.chat.completions.create(
                model=self.model_id,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": text}
                ],
                temperature=0
                # Let the model decide output length; no max_tokens cap
            )
            output = response.choices[0].message.content
            if self.output_format == "json":
                return parse_json_output(text, output)
            else:
                return parse_inline_output(text, output)
        except Exception as e:
            print(f"  Error: {e}")
            return []
    
    def predict_chunked(self, text: str, max_chars: int = 3000) -> List[Dict]:
        """Run inference on long text by chunking."""
        if len(text) <= max_chars:
            return self.predict(text)
        
        all_entities = []
        start = 0
        overlap = 200
        
        while start < len(text):
            end = min(start + max_chars, len(text))
            
            if end < len(text):
                for sep in ['\n\n', '\n', '. ']:
                    last_sep = text[start:end].rfind(sep)
                    if last_sep > max_chars // 2:
                        end = start + last_sep + len(sep)
                        break
            
            chunk = text[start:end]
            chunk_entities = self.predict(chunk)
            
            for entity in chunk_entities:
                entity['start'] += start
                entity['end'] += start
                entity['text'] = text[entity['start']:entity['end']]
                all_entities.append(entity)
            
            if end >= len(text):
                break
            next_start = end - overlap
            start = next_start if next_start > start else end
        
        # Deduplicate
        unique = []
        seen = set()
        for e in sorted(all_entities, key=lambda x: x['start']):
            key = (e['start'], e['end'])
            if key not in seen:
                seen.add(key)
                unique.append(e)
        
        return unique


def evaluate(
    model: ClinicalNERModel,
    notes_df,
    annotations_df,
    val_note_ids: Set[str],
    verbose: bool = True,
    chunk_size: int = 3000
) -> Tuple[Dict, List[Dict]]:
    """Evaluate model on validation notes only."""
    
    # Convert note_id column to string for consistent comparison
    notes_df = notes_df.copy()
    notes_df['note_id'] = notes_df['note_id'].astype(str)
    annotations_df = annotations_df.copy()
    annotations_df['note_id'] = annotations_df['note_id'].astype(str)
    
    # Filter to validation notes
    val_notes = notes_df[notes_df['note_id'].isin(val_note_ids)]
    val_annotations = annotations_df[annotations_df['note_id'].isin(val_note_ids)]
    
    if len(val_notes) == 0:
        raise ValueError(f"No validation notes found. Check that val_note_ids match note_id format. "
                        f"Sample note_ids: {notes_df['note_id'].head().tolist()}, "
                        f"Sample val_ids: {list(val_note_ids)[:5]}")
    
    print(f"Evaluating on {len(val_notes)} validation notes "
          f"({len(val_annotations)} ground truth entities)")
    
    all_char_metrics = []
    all_span_metrics = []
    all_predictions = []
    
    for i, (_, note_row) in enumerate(val_notes.iterrows()):
        note_id = note_row['note_id']
        text = note_row['text']
        
        # Ground truth
        true_anns = annotations_df[annotations_df['note_id'] == note_id].to_dict('records')
        true_entities = [{'start': a['start'], 'end': a['end'], 'text': text[a['start']:a['end']]} 
                        for a in true_anns]
        
        if verbose:
            print(f"[{i+1}/{len(val_notes)}] {note_id}: {len(text)} chars, {len(true_entities)} entities")
        
        # Predict
        pred_entities = model.predict_chunked(text, max_chars=chunk_size)
        
        # Metrics
        char_m = char_level_metrics(pred_entities, true_entities)
        span_m = span_level_metrics(pred_entities, true_entities)
        
        all_char_metrics.append(char_m)
        all_span_metrics.append(span_m)
        
        for e in pred_entities:
            all_predictions.append({'note_id': note_id, **e})
        
        if verbose:
            print(f"    IoU: {char_m['iou']:.3f}, F1: {char_m['f1']:.3f}, "
                  f"Pred: {span_m['num_pred']}, True: {span_m['num_true']}")
    
    # Aggregate
    def avg(lst, key):
        return sum(m[key] for m in lst) / len(lst) if lst else 0
    
    results = {
        'num_val_notes': len(val_notes),
        'num_val_entities': len(val_annotations),
        'num_predictions': len(all_predictions),
        'char_precision': avg(all_char_metrics, 'precision'),
        'char_recall': avg(all_char_metrics, 'recall'),
        'char_f1': avg(all_char_metrics, 'f1'),
        'char_iou': avg(all_char_metrics, 'iou'),
        'span_exact_precision': avg(all_span_metrics, 'exact_precision'),
        'span_exact_recall': avg(all_span_metrics, 'exact_recall'),
        'span_exact_f1': avg(all_span_metrics, 'exact_f1'),
        'span_partial_precision': avg(all_span_metrics, 'partial_precision'),
        'span_partial_recall': avg(all_span_metrics, 'partial_recall'),
    }
    
    return results, all_predictions


def print_results(results: Dict):
    print("\n" + "="*60)
    print("EVALUATION RESULTS (Validation Set)")
    print("="*60)
    print(f"\nNotes: {results['num_val_notes']}")
    print(f"Ground truth entities: {results['num_val_entities']}")
    print(f"Predicted entities: {results['num_predictions']}")
    
    print("\n--- Character-Level (averaged across notes) ---")
    print(f"  Precision: {results['char_precision']:.4f}")
    print(f"  Recall:    {results['char_recall']:.4f}")
    print(f"  F1:        {results['char_f1']:.4f}")
    print(f"  IoU:       {results['char_iou']:.4f}")
    
    print("\n--- Span-Level (averaged across notes) ---")
    print(f"  Exact Precision: {results['span_exact_precision']:.4f}")
    print(f"  Exact Recall:    {results['span_exact_recall']:.4f}")
    print(f"  Exact F1:        {results['span_exact_f1']:.4f}")
    print(f"  Partial Prec:    {results['span_partial_precision']:.4f}")
    print(f"  Partial Recall:  {results['span_partial_recall']:.4f}")
    print("="*60)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate Clinical NER on validation set')
    parser.add_argument('--model', required=True, help='Fine-tuned model ID')
    parser.add_argument('--notes', required=True, help='Path to notes CSV')
    parser.add_argument('--annotations', required=True, help='Path to annotations CSV')
    parser.add_argument('--val-ids', required=True, help='Path to val_note_ids.txt')
    parser.add_argument('--output', default='val_predictions.csv', help='Output file')
    parser.add_argument('--api-key', help='OpenAI API key')
    parser.add_argument('--quiet', action='store_true')
    parser.add_argument('--chunk-size', type=int, default=3000,
                    help='Max characters per chunk during inference.')
    parser.add_argument(
    '--format', choices=['inline', 'json'], default='json',
    help='Model output format (inline or json)'
)

    

    args = parser.parse_args()
    
    print("Loading data...")
    notes_df, annotations_df = load_data(args.notes, args.annotations)
    val_note_ids = load_note_ids(args.val_ids)
    print(f"Loaded {len(notes_df)} notes, {len(val_note_ids)} validation IDs")
    
    print(f"\nModel: {args.model}")
    model = ClinicalNERModel(args.model, args.api_key, output_format=args.format)
    
    results, predictions = evaluate(
        model, notes_df, annotations_df, val_note_ids,
        verbose=not args.quiet,
        chunk_size=args.chunk_size

    )
    
    print_results(results)
    
    # Save predictions
    import csv
    with open(args.output, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['note_id', 'start', 'end', 'text'])
        writer.writeheader()
        writer.writerows(predictions)
    print(f"\nPredictions saved to {args.output}")
    
    # Save metrics
    metrics_file = args.output.replace('.csv', '_metrics.json')
    with open(metrics_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Metrics saved to {metrics_file}")


    # python research/scripts/mention_detection/finetuning-gpt-4/evaluate_finetuned_model.py   
    # --model ft:gpt-4o-mini-2024-07-18:chris-hokamp-personal:clinical-ner:CkUVbEQW   
    # --notes research/data/mimic-iv_notes_training_set.csv   
    # --annotations research/data/train_annotations.csv   
    # --val-ids research/data/finetune_data/val_note_ids.txt   
    # --output research/results/finetuned/val_predictions_metrics-chunk-500.csv   
    # --chunk-size 500

    # python research/scripts/mention_detection/finetuning-gpt-4/evaluate_finetuned_model.py \  
    # --model ft:gpt-4o-mini-2024-07-18:chris-hokamp-personal:clinical-ner:Ckr9jcmZ \   
    # --notes research/data/mimic-iv_notes_training_set.csv \   
    # --annotations research/data/train_annotations.csv \  
    # --val-ids research/data/finetune_data/val_note_ids.txt \  
    # --output research/results/finetuned/val_predictions_json-chunk-3000.csv \ 
    # --chunk-size 3000 \
    # --format json