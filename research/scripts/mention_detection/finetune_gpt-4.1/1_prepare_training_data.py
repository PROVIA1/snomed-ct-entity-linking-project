"""
Prepare training data for GPT-4.1 fine-tuning.

Usage:
    python 1_prepare_training_data.py
    python 1_prepare_training_data.py --notes_path <path> --annotations_path <path>
"""

import json
import warnings
from collections import defaultdict
from pathlib import Path

import pandas as pd
import tiktoken
from tqdm.auto import tqdm

import preprocessing as Preprocessing

warnings.filterwarnings("ignore")
tqdm.pandas()

# Paths
PROGRAM_PATH = Path(__file__).parent
DATA_PATH = Path("research/data")
OUTPUT_DIR = DATA_PATH / "finetune_gpt-4.1_data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Default paths
NOTES_PATH = DATA_PATH / "mimic-iv_notes_training_set.csv"
ANNOTATIONS_PATH = DATA_PATH / "train_annotations.csv"
PROMPT_PATH = PROGRAM_PATH / "prompts" / "prompt.txt"
OUTPUT_PATH = OUTPUT_DIR / "train.jsonl"
VALIDATION_OUTPUT_PATH = OUTPUT_DIR / "validation.jsonl"

# Chunking parameters
MAX_TOKENS_SPLIT = 384
MAX_TOKENS_MERGE = 512

# GPT-4.1 fine-tuning limits
MAX_TOKENS_PER_EXAMPLE = 65536  # GPT-4.1 supports up to 128k context, fine-tuning typically 64k
TARGET_EPOCHS = 3
MIN_TARGET_EXAMPLES = 10
MAX_TARGET_EXAMPLES = 50000

# Cost per 1M tokens (approximate, check OpenAI pricing for current rates)
TRAINING_COST_PER_1M_TOKENS = 25.0  # USD for GPT-4.1 fine-tuning


def get_encoding():
    """Get o200k_base encoding for GPT-4.1."""
    return tiktoken.get_encoding("o200k_base")


def count_tokens(text: str, encoding) -> int:
    return len(encoding.encode(text))


def count_message_tokens(messages: list, encoding) -> int:
    """Count content tokens only (not role metadata)."""
    return sum(count_tokens(m.get("content", ""), encoding) for m in messages)


def count_assistant_tokens(messages: list, encoding) -> int:
    return sum(
        count_tokens(m.get("content", ""), encoding)
        for m in messages
        if m.get("role") == "assistant"
    )


TOKEN_LIMIT_BUFFER = 1000
EFFECTIVE_MAX_TOKENS = MAX_TOKENS_PER_EXAMPLE - TOKEN_LIMIT_BUFFER


class TiktokenWrapper:
    """Wrapper to give tiktoken a HuggingFace-like interface for preprocessing.py."""

    def __init__(self):
        self.encoding = tiktoken.get_encoding("o200k_base")

    def tokenize(self, text: str) -> list:
        return self.encoding.encode(text)

    def encode(self, text: str) -> list:
        return self.encoding.encode(text)

    def decode(self, token_ids: list) -> str:
        return self.encoding.decode(token_ids)


def validate_message_format(example: dict) -> list:
    """Check if example has valid OpenAI format. Returns list of errors."""
    errors = []

    if not isinstance(example, dict):
        errors.append("Example is not a dictionary")
        return errors

    if "messages" not in example:
        errors.append("Missing 'messages' key")
        return errors

    messages = example["messages"]

    if not isinstance(messages, list):
        errors.append("'messages' is not a list")
        return errors

    if len(messages) == 0:
        errors.append("'messages' list is empty")
        return errors

    has_assistant = False

    for i, msg in enumerate(messages):
        if not isinstance(msg, dict):
            errors.append(f"Message {i} is not a dictionary")
            continue

        if "role" not in msg:
            errors.append(f"Message {i} missing 'role'")
        elif msg["role"] not in ["system", "user", "assistant"]:
            errors.append(f"Message {i} has invalid role: {msg['role']}")
        elif msg["role"] == "assistant":
            has_assistant = True

        if "content" not in msg:
            errors.append(f"Message {i} missing 'content'")
        elif not isinstance(msg["content"], str):
            errors.append(f"Message {i} content is not a string")
        elif len(msg["content"].strip()) == 0:
            errors.append(f"Message {i} has empty content")

    if not has_assistant:
        errors.append("No assistant message found")

    return errors


def validate_dataset(examples: list) -> dict:
    """Validate dataset and return stats."""
    encoding = get_encoding()

    stats = {
        "total_examples": len(examples),
        "valid_examples": 0,
        "invalid_examples": 0,
        "format_errors": defaultdict(int),
        "token_counts": [],
        "assistant_token_counts": [],
        "examples_exceeding_limit": 0,
    }

    for example in examples:
        errors = validate_message_format(example)

        if errors:
            stats["invalid_examples"] += 1
            for error in errors:
                stats["format_errors"][error] += 1
        else:
            stats["valid_examples"] += 1

            # Count tokens
            token_count = count_message_tokens(example["messages"], encoding)
            assistant_tokens = count_assistant_tokens(example["messages"], encoding)

            stats["token_counts"].append(token_count)
            stats["assistant_token_counts"].append(assistant_tokens)

            if token_count > EFFECTIVE_MAX_TOKENS:
                stats["examples_exceeding_limit"] += 1

    return stats


def print_validation_report(stats: dict):
    """Print validation stats."""
    print("\n" + "=" * 60)
    print("DATASET VALIDATION REPORT")
    print("=" * 60)

    print(f"\nTotal examples: {stats['total_examples']}")
    print(f"Valid examples: {stats['valid_examples']}")
    print(f"Invalid examples: {stats['invalid_examples']}")

    if stats["format_errors"]:
        print("\nFormat errors found:")
        for error, count in stats["format_errors"].items():
            print(f"  - {error}: {count}")

    if stats["token_counts"]:
        import numpy as np
        tokens = np.array(stats["token_counts"])

        print(f"\nToken statistics:")
        print(f"  Min tokens: {tokens.min()}")
        print(f"  Max tokens: {tokens.max()}")
        print(f"  Mean tokens: {tokens.mean():.1f}")
        print(f"  Median tokens: {np.median(tokens):.1f}")
        print(f"  95th percentile: {np.percentile(tokens, 95):.1f}")
        print(f"  Total tokens: {tokens.sum():,}")

        print(f"\nExamples exceeding {EFFECTIVE_MAX_TOKENS} tokens (with {TOKEN_LIMIT_BUFFER} buffer): {stats['examples_exceeding_limit']}")

        # Cost estimation
        total_tokens = tokens.sum()
        estimated_epochs = TARGET_EPOCHS
        billable_tokens = total_tokens * estimated_epochs
        estimated_cost = (billable_tokens / 1_000_000) * TRAINING_COST_PER_1M_TOKENS

        print(f"\nCost estimation (at ~${TRAINING_COST_PER_1M_TOKENS}/1M tokens):")
        print(f"  Training epochs: {estimated_epochs}")
        print(f"  Billable tokens: {billable_tokens:,}")
        print(f"  Estimated cost: ${estimated_cost:.2f}")

    print("=" * 60)


def load_prompt() -> str:
    with open(PROMPT_PATH, "r", encoding="utf-8") as f:
        return f.read().strip()


def split_annotated_words(df_notes):
    """Assign annotations to chunks."""
    df_notes["annotated_words_chunks"] = [[] for _ in range(len(df_notes))]
    df_notes["chunks_annotated"] = [[] for _ in range(len(df_notes))]
    missing_annotations = 0

    for i, row in df_notes.iterrows():
        for i_chunk, chunk in enumerate(row["text_chunks_mini_sections"]):
            chunk_index = [
                int(row["text_chunks_mini_sections_indices"][i_chunk][0]),
                int(row["text_chunks_mini_sections_indices"][i_chunk][1]),
            ]
            # Filter annotations that fall within this chunk
            curr_annotated_words = list(
                filter(
                    lambda x: chunk_index[0] <= int(x[1]) and int(x[2]) <= chunk_index[1] + 1,
                    row["annotated_words"],
                )
            )
            df_notes.iloc[i]["annotated_words_chunks"].append(curr_annotated_words)
            # Create annotated version of chunk
            df_notes.iloc[i]["chunks_annotated"].append(
                Preprocessing.annotatate_notes(
                    chunk,
                    row["text_chunks_mini_sections_indices"][i_chunk][0],
                    curr_annotated_words,
                )
            )
        missing_annotations += len(row["annotated_words"]) - sum(
            len(x) for x in row["annotated_words_chunks"]
        )

    print(f"Missing annotations (not in any chunk): {missing_annotations}")
    return df_notes


def strip_tags(s: str) -> str:
    """Remove annotation tags from text."""
    return s.replace("<t>", "").replace("</t>", "")


def tags_well_formed(s: str) -> bool:
    """Check that tags are properly nested (no overlapping/nested tags)."""
    i = 0
    stack = 0
    while True:
        next_open = s.find("<t>", i)
        next_close = s.find("</t>", i)
        if next_open == -1 and next_close == -1:
            break
        if next_open != -1 and (next_close == -1 or next_open < next_close):
            stack += 1
            if stack > 1:  # Nested tag detected
                return False
            i = next_open + 3
        else:
            stack -= 1
            if stack < 0:  # Close without open
                return False
            i = next_close + 4
    return stack == 0


def validate_chunk_annotation(chunk: str, annotated_chunk: str) -> tuple[bool, str | None]:
    """
    Validate that annotated chunk is well-formed.
    Returns (is_valid, error_reason).
    Error reasons are stable keys: 'unmatched_tags', 'malformed_tags', 'text_mismatch'
    """
    # Check for unmatched tag counts
    open_tags = annotated_chunk.count("<t>")
    close_tags = annotated_chunk.count("</t>")
    if open_tags != close_tags:
        return False, "unmatched_tags"

    # Check for nested/overlapping tags
    if not tags_well_formed(annotated_chunk):
        return False, "malformed_tags"

    # Check that stripping tags recovers original chunk exactly
    stripped = strip_tags(annotated_chunk)
    if stripped != chunk:
        return False, "text_mismatch"

    return True, None


def create_openai_jsonl(df_notes, system_prompt: str, output_path: Path, validation_split: float = 0.1):
    """Write train/val JSONL. Splits by note_id first to prevent leakage."""
    import random
    random.seed(42)

    note_ids = df_notes["note_id"].unique().tolist()
    random.shuffle(note_ids)

    if validation_split > 0:
        split_idx = int(len(note_ids) * (1 - validation_split))
        train_note_ids = set(note_ids[:split_idx])
        val_note_ids = set(note_ids[split_idx:])
        print(f"Split: {len(train_note_ids)} notes for training, {len(val_note_ids)} notes for validation")
    else:
        train_note_ids = set(note_ids)
        val_note_ids = set()

    train_examples = []
    val_examples = []

    # Track dropped chunks (keys match validate_chunk_annotation error reasons)
    dropped_counts = {"unmatched_tags": 0, "malformed_tags": 0, "text_mismatch": 0}

    for _, row in tqdm(df_notes.iterrows(), total=len(df_notes), desc="Creating examples"):
        note_id = row["note_id"]
        is_train = note_id in train_note_ids

        for i_chunk, chunk in enumerate(row["text_chunks_mini_sections"]):
            annotated_chunk = row["chunks_annotated"][i_chunk]

            # Validate annotation integrity
            is_valid, error_reason = validate_chunk_annotation(chunk, annotated_chunk)
            if not is_valid:
                dropped_counts[error_reason] += 1
                continue

            # OpenAI chat format
            example = {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": chunk},
                    {"role": "assistant", "content": annotated_chunk}
                ]
            }

            if is_train:
                train_examples.append(example)
            else:
                val_examples.append(example)

    # Report dropped chunks
    total_dropped = sum(dropped_counts.values())
    if total_dropped > 0:
        print(f"Dropped {total_dropped} chunks with invalid annotations:")
        for reason, count in dropped_counts.items():
            if count > 0:
                print(f"  - {reason}: {count}")

    random.shuffle(train_examples)
    random.shuffle(val_examples)  # Shuffle validation too

    with open(output_path, "w", encoding="utf-8") as f:
        for example in train_examples:
            f.write(json.dumps(example, ensure_ascii=False) + "\n")
    print(f"Wrote {len(train_examples)} training examples to {output_path}")

    if val_examples:
        val_path = output_path.parent / "validation.jsonl"
        with open(val_path, "w", encoding="utf-8") as f:
            for example in val_examples:
                f.write(json.dumps(example, ensure_ascii=False) + "\n")
        print(f"Wrote {len(val_examples)} validation examples to {val_path}")

    return train_examples, val_examples


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Prepare GPT-4.1 fine-tuning data",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--notes_path", type=str, default=str(NOTES_PATH),
                        help="Path to notes CSV file")
    parser.add_argument("--annotations_path", type=str, default=str(ANNOTATIONS_PATH),
                        help="Path to annotations CSV file")
    parser.add_argument("--output_path", type=str, default=str(OUTPUT_PATH),
                        help="Path to output JSONL file")
    parser.add_argument("--max_tokens_split", type=int, default=MAX_TOKENS_SPLIT,
                        help="Max tokens for splitting chunks")
    parser.add_argument("--max_tokens_merge", type=int, default=MAX_TOKENS_MERGE,
                        help="Max tokens for merging chunks")
    parser.add_argument("--validation_split", type=float, default=0.1,
                        help="Fraction of data for validation (0 to disable)")
    parser.add_argument("--skip_validation", action="store_true",
                        help="Skip dataset validation")
    args = parser.parse_args()

    print("=" * 60)
    print("GPT-4.1 Fine-Tuning Data Preparation")
    print("=" * 60)
    print(f"\nNotes path: {args.notes_path}")
    print(f"Annotations path: {args.annotations_path}")
    print(f"Output path: {args.output_path}")
    print(f"Max tokens split: {args.max_tokens_split}")
    print(f"Max tokens merge: {args.max_tokens_merge}")
    print(f"Validation split: {args.validation_split}")

    system_prompt = load_prompt()
    print(f"\nSystem prompt loaded ({len(system_prompt)} chars)")

    tokenizer = TiktokenWrapper()

    print("\nLoading notes...")
    df_notes = Preprocessing.load_notes(args.notes_path)
    print(f"Loaded {len(df_notes)} notes")

    print("Loading annotations...")
    df_annotations = Preprocessing.load_annotations(args.annotations_path)
    print(f"Loaded {len(df_annotations)} annotations")

    print("\nSplitting documents into chunks...")
    df_notes = Preprocessing.split_documents(df_notes, tokenizer, max_tokens=args.max_tokens_split)

    print("Merging small chunks...")
    df_notes = Preprocessing.merge_chuncks(df_notes, tokenizer, max_tokens=args.max_tokens_merge)

    print("Adding annotations to notes...")
    df_notes = Preprocessing.add_annotations_to_notes(df_notes, df_annotations)

    print("Splitting annotations into chunks...")
    df_notes = split_annotated_words(df_notes)

    print("\nCreating JSONL files...")
    train_examples, val_examples = create_openai_jsonl(
        df_notes,
        system_prompt,
        Path(args.output_path),
        validation_split=args.validation_split
    )

    if not args.skip_validation:
        print("\nValidating training dataset...")
        stats = validate_dataset(train_examples)
        print_validation_report(stats)

        if val_examples:
            print("\nValidating validation dataset...")
            val_stats = validate_dataset(val_examples)
            print(f"Validation set: {val_stats['valid_examples']} valid, {val_stats['invalid_examples']} invalid")

    print("\nDone! Next steps:")
    print("  1. Review the generated JSONL files")
    print("  2. Run: python 2_finetune.py --training_file train.jsonl")


if __name__ == "__main__":
    main()

# python research/scripts/mention_detection/finetune_gpt-4.1/1_prepare_training_data.py