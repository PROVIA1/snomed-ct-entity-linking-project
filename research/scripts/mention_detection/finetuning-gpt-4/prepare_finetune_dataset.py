"""
SNOMED CT Clinical Entity Recognition - OpenAI Fine-tuning Data Preparation
"""

import json
import random
from typing import List, Dict, Tuple
from pathlib import Path

try:
    from load_data import load_mimic_notes, load_train_annotations
    HAS_LOAD_DATA = True
except ImportError:
    HAS_LOAD_DATA = False
    import pandas as pd


def load_data(notes_path: str, annotations_path: str):
    if HAS_LOAD_DATA:
        data_dir = str(Path(notes_path).parent)
        return load_mimic_notes(data_dir), load_train_annotations(data_dir)
    import pandas as pd
    return pd.read_csv(notes_path), pd.read_csv(annotations_path)


def extract_annotated_spans(text: str, annotations: List[Dict]) -> List[Dict]:
    spans = []
    for ann in annotations:
        start, end = ann['start'], ann['end']
        if 0 <= start < len(text) and 0 < end <= len(text) and start < end:
            spans.append({
                'text': text[start:end],
                'start': start,
                'end': end,
                'concept_id': ann.get('concept_id')
            })
    return sorted(spans, key=lambda x: x['start'])


def format_output_inline(text: str, annotations: List[Dict]) -> str:
    spans = extract_annotated_spans(text, annotations)
    if not spans:
        return text
    result = text
    for span in reversed(spans):
        result = result[:span['start']] + f"[[{result[span['start']:span['end']]}]]" + result[span['end']:]
    return result


def format_output_json(text: str, annotations: List[Dict]) -> str:
    spans = extract_annotated_spans(text, annotations)
    return json.dumps([{"entity": s['text'], "start": s['start'], "end": s['end']} for s in spans], ensure_ascii=False)


def chunk_text_with_annotations(
    text: str, 
    annotations: List[Dict], 
    max_chars: int = 2000,
    overlap: int = 200
) -> List[Tuple[str, List[Dict], int]]:
    """Split long text into chunks, extending boundaries to preserve entities."""
    if len(text) <= max_chars:
        return [(text, annotations, 0)]
    
    sorted_anns = sorted(annotations, key=lambda x: x['start'])
    chunks = []
    start = 0
    
    while start < len(text):
        end = min(start + max_chars, len(text))
        
        # Extend end to include any entity that starts in chunk but extends past it
        for ann in sorted_anns:
            if start <= ann['start'] < end < ann['end']:
                end = min(ann['end'] + 50, len(text))
        
        # Try to break at sentence boundary (avoiding entity splits)
        if end < len(text):
            search_start = max(start + max_chars // 2, start)
            for sep in ['\n\n', '\n', '. ', '? ', '! ']:
                last_sep = text[search_start:end].rfind(sep)
                if last_sep > 0:
                    candidate = search_start + last_sep + len(sep)
                    if not any(ann['start'] < candidate < ann['end'] for ann in sorted_anns):
                        end = candidate
                        break
        
        chunk_text = text[start:end]
        chunk_anns = [
            {'start': ann['start'] - start, 'end': ann['end'] - start, 'concept_id': ann.get('concept_id')}
            for ann in sorted_anns if ann['start'] >= start and ann['end'] <= end
        ]
        chunks.append((chunk_text, chunk_anns, start))
        
        # Simple overlap logic
        if end >= len(text):
            break
        next_start = end - overlap
        if next_start <= start:
            start = end
        else:
            start = next_start
    
    return chunks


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


def create_training_example(text: str, annotations: List[Dict], output_format: str = 'json') -> Dict:
    if output_format == 'json':
        system_prompt = SYSTEM_PROMPT_JSON
        assistant_response = format_output_json(text, annotations)
    else:
        system_prompt = SYSTEM_PROMPT_INLINE
        assistant_response = format_output_inline(text, annotations)
    
    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": text},
            {"role": "assistant", "content": assistant_response}
        ]
    }


def prepare_finetune_dataset(
    notes_df, 
    annotations_df,
    output_format: str = 'json',
    max_chunk_chars: int = 2000,
    chunk_overlap: int = 200,
    train_ratio: float = 0.9,
    random_seed: int = 42,
    output_dir: str  = None,
) -> Tuple[List[Dict], List[Dict]]:
    """
    Prepare fine-tuning dataset with note-level train/val split.
    
    Split is done at the note level BEFORE chunking to prevent data leakage
    (chunks from same note won't appear in both train and val).
    """
    # Get unique note IDs and shuffle them
    note_ids = notes_df['note_id'].unique().tolist()
    random.seed(random_seed)
    random.shuffle(note_ids)
    
    # Split note IDs into train/val
    split_idx = int(len(note_ids) * train_ratio)
    train_note_ids = set(note_ids[:split_idx])
    val_note_ids = set(note_ids[split_idx:])
    
    print(f"  Split: {len(train_note_ids)} train notes, {len(val_note_ids)} val notes")

       # SAVE NOTE IDS FOR EVALUATION
    if output_dir is None:
        raise ValueError("output_dir must be provided to save note ID files.")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    with open(out_path / "train_note_ids.txt", "w") as f:
        for nid in sorted(train_note_ids):
            f.write(str(nid) + "\n")

    with open(out_path / "val_note_ids.txt", "w") as f:
        for nid in sorted(val_note_ids):
            f.write(str(nid) + "\n")


    
    train_examples = []
    val_examples = []
    
    for _, note_row in notes_df.iterrows():
        note_id = note_row['note_id']
        text = note_row['text']
        note_anns = annotations_df[annotations_df['note_id'] == note_id].to_dict('records')
        
        # Chunk the note
        chunks = chunk_text_with_annotations(text, note_anns, max_chunk_chars, chunk_overlap)
        
        # All chunks from this note go to same split
        target_list = train_examples if note_id in train_note_ids else val_examples
        
        for chunk_text, chunk_anns, _ in chunks:
            if chunk_text.strip():
                target_list.append(create_training_example(chunk_text, chunk_anns, output_format))
    
    # Shuffle within each split
    random.shuffle(train_examples)
    random.shuffle(val_examples)
    
    return train_examples, val_examples


def save_jsonl(examples: List[Dict], filepath: str):
    with open(filepath, 'w', encoding='utf-8') as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    import argparse
    import os
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--notes', default='research/data/mimic-iv_notes_training_set.csv')
    parser.add_argument('--annotations', default='research/data/train_annotations.csv')
    parser.add_argument('--output-dir', default='finetune_data')
    parser.add_argument('--format', choices=['inline', 'json'], default='json')
    parser.add_argument('--max-chunk-chars', type=int, default=2000)
    parser.add_argument('--chunk-overlap', type=int, default=200)
    parser.add_argument('--train-ratio', type=float, default=0.9)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("Loading data...")
    notes_df, annotations_df = load_data(args.notes, args.annotations)
    print(f"Loaded {len(notes_df)} notes with {len(annotations_df)} annotations")
    
    print(f"\nPreparing dataset (note-level split to prevent leakage)...")
    train, val = prepare_finetune_dataset(
        notes_df,
        annotations_df,
        output_format=args.format,
        max_chunk_chars=args.max_chunk_chars,
        chunk_overlap=args.chunk_overlap,
        train_ratio=args.train_ratio,
        random_seed=args.seed,
        output_dir=args.output_dir
    )
    
    save_jsonl(train, f'{args.output_dir}/train_{args.format}.jsonl')
    save_jsonl(val, f'{args.output_dir}/val_{args.format}.jsonl')
    print(f"\nCreated {len(train)} training, {len(val)} validation examples")
    print(f"Saved to {args.output_dir}/")

    #usage
    # python research/scripts/mention_detection/finetuning/prepare_finetune_dataset.py     --notes research/data/mimic-iv_notes_training_set.csv     --annotations research/data/train_annotations.csv     --output-dir research/data/finetune_data     --format inline