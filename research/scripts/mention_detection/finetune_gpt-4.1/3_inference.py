"""
Run inference with fine-tuned GPT-4.1.

Usage:
    python 3_inference.py --model_id <model-id>
"""

import argparse
import json
import sys
import warnings
from pathlib import Path

import pandas as pd
import tiktoken
from openai import OpenAI
from tqdm.auto import tqdm

import preprocessing as Preprocessing

warnings.filterwarnings("ignore")
tqdm.pandas()

# Paths
PROGRAM_PATH = Path(__file__).parent
DATA_PATH = Path("research/data")
RESULTS_DIR = Path("research/results") / "gpt-4.1_output"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Default paths
NOTES_PATH = DATA_PATH / "mimic-iv_notes_test_set.csv"
PROMPT_PATH = PROGRAM_PATH / "prompts" / "prompt.txt"
OUTPUT_PATH = RESULTS_DIR / "stage1_predictions_gpt_4.1.csv"

# Chunking parameters
MAX_TOKENS_SPLIT = 318
MAX_TOKENS_MERGE = 512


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


def load_prompt():
    with open(PROMPT_PATH, "r") as f:
        return f.read().strip()


ENCODING = tiktoken.get_encoding("o200k_base")


def run_inference_on_chunk(
    client: OpenAI,
    model_id: str,
    system_prompt: str,
    chunk: str,
    max_retries: int = 2
) -> tuple[str | None, str | None]:
    """
    Returns (output, failure_reason) where failure_reason is None on success,
    or one of: 'empty', 'truncated', 'malformed_tags'
    """
    input_tokens = len(ENCODING.encode(chunk))
    # Account for system prompt + overhead, cap reasonably
    base_max_tokens = input_tokens + 300  # +300 for tags overhead

    for attempt in range(max_retries + 1):
        # Increase max_tokens on retry for truncation
        max_tokens = min(base_max_tokens + (attempt * 200), 8192)

        response = client.chat.completions.create(
            model=model_id,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": chunk},
            ],
            temperature=0.0,
            max_tokens=max_tokens,
        )
        output = response.choices[0].message.content

        if output is None:
            continue

        # Check for malformed tags first (can't recover from this easily)
        open_tags = output.count("<t>")
        close_tags = output.count("</t>")
        if open_tags != close_tags:
            # On last attempt, try to salvage by removing incomplete tag at end
            if attempt == max_retries and open_tags == close_tags + 1:
                last_open = output.rfind("<t>")
                if last_open != -1 and "</t>" not in output[last_open:]:
                    output = output[:last_open]
                    if output.count("<t>") == output.count("</t>"):
                        return output, None
            continue

        # Check for truncation by comparing text without tags
        output_stripped = output.replace("<t>", "").replace("</t>", "")
        # Allow some variance - model might normalize whitespace slightly
        if len(output_stripped) < len(chunk) * 0.85:
            continue

        return output, None

    # Determine failure reason for logging
    if output is None:
        return None, "empty"

    output_stripped = output.replace("<t>", "").replace("</t>", "")
    if len(output_stripped) < len(chunk) * 0.85:
        return None, "truncated"

    if output.count("<t>") != output.count("</t>"):
        return None, "malformed_tags"

    return None, "unknown"


def extract_entities_from_output(note_id: str, text: str, chunk_indices: list, output: str, dict_sections: dict):
    """Extract entities from model output. Returns (entities, chunks_to_check)."""
    if output is None:
        return [], []
    entities, chunks_to_check = Preprocessing.get_annotations_from_inference_new(
        note_id, text, dict_sections, chunk_indices, output
    )
    return entities, chunks_to_check


def main():
    parser = argparse.ArgumentParser(description="Run inference with fine-tuned GPT-4.1")
    parser.add_argument("--model_id", type=str, required=True, help="Fine-tuned model ID")
    parser.add_argument("--notes_path", type=str, default=str(NOTES_PATH))
    parser.add_argument("--output_path", type=str, default=str(OUTPUT_PATH))
    parser.add_argument("--max_tokens_split", type=int, default=MAX_TOKENS_SPLIT)
    parser.add_argument("--max_tokens_merge", type=int, default=MAX_TOKENS_MERGE)
    args = parser.parse_args()

    print(f"Model ID: {args.model_id}")
    print(f"Notes path: {args.notes_path}")
    print(f"Output path: {args.output_path}")

    client = OpenAI()

    system_prompt = load_prompt()
    print(f"System prompt loaded ({len(system_prompt)} chars)")

    tokenizer = TiktokenWrapper()

    print("Loading notes...")
    df_notes = Preprocessing.load_notes(args.notes_path)
    print(f"Loaded {len(df_notes)} notes")

    print("Splitting documents into chunks...")
    df_notes = Preprocessing.split_documents(df_notes, tokenizer, max_tokens=args.max_tokens_split)

    print("Merging small chunks...")
    df_notes = Preprocessing.merge_chuncks(df_notes, tokenizer, max_tokens=args.max_tokens_merge)

    print("Running inference...")
    all_entities = []
    total_chunks = 0
    failure_counts = {"empty": 0, "truncated": 0, "malformed_tags": 0, "unknown": 0}

    for _, row in tqdm(df_notes.iterrows(), total=len(df_notes), desc="Processing notes"):
        note_id = row["note_id"]
        text = row["text"]
        dict_sections = row["dict_sections"]

        note_entities = []

        for i_chunk, chunk in enumerate(row["text_chunks_mini_sections"]):
            total_chunks += 1
            chunk_indices = row["text_chunks_mini_sections_indices"][i_chunk]

            output, failure_reason = run_inference_on_chunk(client, args.model_id, system_prompt, chunk)

            if failure_reason:
                failure_counts[failure_reason] += 1
                print(f"WARNING: {failure_reason} - note {note_id} chunk {i_chunk}")

            entities, _ = extract_entities_from_output(
                note_id, text, chunk_indices, output, dict_sections
            )
            note_entities.extend(entities)

        note_entities = Preprocessing.remove_dupplicates(note_entities)
        all_entities.extend(note_entities)

    print("Creating submission file...")
    submission_data = []
    for entity in all_entities:
        submission_data.append({
            "note_id": entity[0],
            "start": int(entity[1]),
            "end": int(entity[2]),
            "text": entity[4],
        })

    df_submission = pd.DataFrame(submission_data)
    df_submission = df_submission.sort_values(["note_id", "start"]).reset_index(drop=True)
    df_submission.to_csv(args.output_path, index=False)

    print(f"\nResults saved to {args.output_path}")
    print(f"Total entities extracted: {len(df_submission)}")

    total_failures = sum(failure_counts.values())
    if total_chunks > 0:
        print(f"Chunks processed: {total_chunks}, failed: {total_failures} ({100*total_failures/total_chunks:.1f}%)")
        if total_failures > 0:
            print(f"  - truncated: {failure_counts['truncated']}, malformed_tags: {failure_counts['malformed_tags']}, empty: {failure_counts['empty']}")


if __name__ == "__main__":
    main()
