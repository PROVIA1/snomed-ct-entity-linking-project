"""
Quick test script to verify data loading and processing
Run this before full training to catch any issues
"""

import sys
import sys, os
sys.path.append(os.getcwd())


from train_clinical_ner import NERDataProcessor, Config
from transformers import AutoTokenizer
import pandas as pd

def test_data_loading():
    """Test that data loads correctly"""
    print("="*80)
    print("Testing Data Loading")
    print("="*80)
    
    # Load tokenizer and processor
    tokenizer = AutoTokenizer.from_pretrained(Config.MODEL_NAME)
    processor = NERDataProcessor(tokenizer)
    
    # Load data using processor (same as training - forces note_id to string)
    notes, annotations = processor.load_data(Config.TRAIN_NOTES, Config.TRAIN_ANNOTATIONS)
    
    # Guard against empty datasets
    if len(notes) == 0 or len(annotations) == 0:
        print("✗ No notes or annotations loaded! Check paths/CSVs.")
        print(f"  Notes path: {Config.TRAIN_NOTES}")
        print(f"  Annotations path: {Config.TRAIN_ANNOTATIONS}")
        return False
    
    print(f"✓ Loaded {len(notes)} notes")
    print(f"✓ Loaded {len(annotations)} annotations")
    print(f"✓ Unique notes in annotations: {annotations['note_id'].nunique()}")
    
    # Verify note_id is string (consistent with training)
    print(f"✓ note_id type: {type(notes['note_id'].iloc[0])} (should be str)")
    assert isinstance(notes['note_id'].iloc[0], str), "note_id should be string!"
    
    # Check alignment
    sample_note_id = annotations.iloc[0]['note_id']
    sample_note = notes[notes['note_id'] == sample_note_id]['text'].iloc[0]
    sample_anns = annotations[annotations['note_id'] == sample_note_id]
    
    print(f"\n✓ Sample note ID: {sample_note_id}")
    print(f"✓ Note length: {len(sample_note)} chars")
    print(f"✓ Annotations for this note: {len(sample_anns)}")
    
    # Verify annotations align with text
    print("\nVerifying annotation alignment...")
    errors = 0
    for i, (_, row) in enumerate(sample_anns.head(10).iterrows()):
        start, end = row['start'], row['end']
        if start >= len(sample_note) or end > len(sample_note):
            print(f"  ✗ Annotation {i}: [{start}:{end}] out of bounds!")
            errors += 1
        else:
            entity_text = sample_note[start:end]
            print(f"  ✓ [{start}:{end}] '{entity_text[:50]}...'")
    
    if errors == 0:
        print("\n✓ All annotations align correctly!")
    else:
        print(f"\n✗ Found {errors} alignment errors!")
        return False
    
    return True

def test_tokenization():
    """Test BIO tagging and tokenization"""
    print("\n" + "="*80)
    print("Testing Tokenization and BIO Tagging")
    print("="*80)
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(Config.MODEL_NAME)
    print(f"✓ Loaded tokenizer: {Config.MODEL_NAME}")
    
    # Create processor
    processor = NERDataProcessor(tokenizer)
    
    # Load data using processor (same as training - forces note_id to string)
    notes, annotations = processor.load_data(Config.TRAIN_NOTES, Config.TRAIN_ANNOTATIONS)
    
    # Guard against empty datasets
    if len(notes) == 0:
        print("✗ No notes loaded! Check paths/CSVs.")
        return False
    
    # Process first note
    sample_note_id = notes.iloc[0]['note_id']
    sample_text = notes.iloc[0]['text']
    
    print(f"\n✓ Processing note: {sample_note_id}")
    print(f"✓ Text length: {len(sample_text)} chars")
    
    examples = processor.process_note(sample_note_id, sample_text, annotations, Config.MAX_LEN - 2)
    
    print(f"✓ Created {len(examples)} examples (chunks)")
    
    # Show first example
    if examples:
        example = examples[0]
        print(f"\n✓ First example:")
        print(f"  Tokens: {len(example['tokens'])}")
        print(f"  Labels: {len(example['labels'])}")
        
        # Show some tokens with labels
        print(f"\n  Sample tokens and labels:")
        entity_count = 0
        for i, (token, label) in enumerate(zip(example['tokens'][:50], example['labels'][:50])):
            if label != 'O':
                print(f"    {i:3d}. '{token:20s}' -> {label}")
                entity_count += 1
        
        if entity_count == 0:
            print("    (No entities in first 50 tokens)")
        else:
            print(f"\n  ✓ Found {entity_count} entity tokens in sample")
    else:
        print("  ⚠ Warning: No examples created from first note")
    
    return True

def test_full_pipeline():
    """Test the full data processing pipeline"""
    print("\n" + "="*80)
    print("Testing Full Pipeline")
    print("="*80)
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(Config.MODEL_NAME)
    processor = NERDataProcessor(tokenizer)
    
    # Load data
    notes, annotations = processor.load_data(Config.TRAIN_NOTES, Config.TRAIN_ANNOTATIONS)
    
    # Process first 3 notes
    print(f"\nProcessing first 3 notes...")
    test_notes = notes.head(3)
    all_examples = []
    
    for _, note_row in test_notes.iterrows():
        examples = processor.process_note(
            note_row['note_id'], 
            note_row['text'], 
            annotations, 
            Config.MAX_LEN - 2
        )
        all_examples.extend(examples)
    
    print(f"✓ Created {len(all_examples)} total examples")
    
    # Count entity statistics
    total_tokens = sum(len(ex['tokens']) for ex in all_examples)
    entity_tokens = sum(sum(1 for label in ex['labels'] if label != 'O') for ex in all_examples)
    
    # Guard against zero division
    if total_tokens == 0:
        print("✗ No tokens produced in examples – something is wrong with processing.")
        return False
    
    print(f"✓ Total tokens: {total_tokens:,}")
    print(f"✓ Entity tokens: {entity_tokens:,} ({100*entity_tokens/total_tokens:.2f}%)")
    
    # Label distribution (flexible - handles any labels)
    label_counts = {}
    for ex in all_examples:
        for label in ex['labels']:
            if label not in label_counts:
                label_counts[label] = 0
            label_counts[label] += 1
    
    print(f"\n✓ Label distribution:")
    for label, count in sorted(label_counts.items()):
        print(f"    {label:12s}: {count:6,} ({100*count/total_tokens:.2f}%)")
    
    # Verify expected labels exist
    expected_labels = ['O', 'B-CONCEPT', 'I-CONCEPT']
    missing_labels = [label for label in expected_labels if label not in label_counts]
    if missing_labels:
        print(f"\n⚠ Warning: Expected labels not found: {missing_labels}")
        print("  This might indicate a labeling issue.")
    
    return True

def main():
    """Run all tests"""
    print("\n" + "="*80)
    print("MIMIC-IV Medical NER - Data Verification")
    print("="*80)
    
    try:
        # Test 1: Data loading
        if not test_data_loading():
            print("\n✗ Data loading test FAILED")
            return False
        
        # Test 2: Tokenization
        if not test_tokenization():
            print("\n✗ Tokenization test FAILED")
            return False
        
        # Test 3: Full pipeline
        if not test_full_pipeline():
            print("\n✗ Full pipeline test FAILED")
            return False
        
        print("\n" + "="*80)
        print("✓ ALL TESTS PASSED!")
        print("="*80)
        print("\nYou're ready to train! Run:")
        print("  python train_clinical_ner.py")
        print("="*80)
        
        return True
        
    except Exception as e:
        print(f"\n✗ ERROR: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)