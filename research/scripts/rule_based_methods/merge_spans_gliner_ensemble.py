#!/usr/bin/env python3
"""
Merge span predictions from multiple sources.
Simply concatenates inputs - deduplication happens in the cleanup stage.
"""

import argparse
from pathlib import Path
from typing import List
import pandas as pd


def normalize_mention_column(df: pd.DataFrame, path: str) -> pd.DataFrame:
    """Ensure dataframe has a 'mention' column."""
    if "mention" in df.columns:
        df["mention"] = df["mention"].fillna("").astype(str)
    elif "text" in df.columns:
        df["mention"] = df["text"].fillna("").astype(str)
    else:
        raise ValueError(f"{path} must contain either 'mention' or 'text' column")
    return df


def merge_spans(dfs: List[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate span dataframes. Deduplication happens in cleanup stage."""
    all_spans = pd.concat(dfs, ignore_index=True)
    if all_spans.empty:
        return all_spans
    return all_spans.sort_values(["note_id", "start"]).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description="Merge span predictions from multiple sources")
    parser.add_argument("--inputs", nargs="+", required=True, help="Input CSV files to merge")
    parser.add_argument("--output", type=str, required=True, help="Output CSV path")
    args = parser.parse_args()

    print(f"\nMerging {len(args.inputs)} span files")

    required_cols = {"note_id", "start", "end"}

    dfs = []
    for i, path in enumerate(args.inputs):
        df = pd.read_csv(path)

        # Validate required columns
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"{path} missing columns: {missing}")

        df = normalize_mention_column(df, path)

        # Remove empty mentions
        empty = (df["mention"].str.strip().str.len() == 0).sum()
        if empty > 0:
            print(f"  Removing {empty} empty mentions from {Path(path).name}")
        df = df[df["mention"].str.strip().str.len() > 0]

        # Add source column if not present
        if "source" not in df.columns:
            df["source"] = Path(path).stem

        df = df[["note_id", "start", "end", "mention", "source"]]
        print(f"  [{i}] {Path(path).name}: {len(df):,} spans")
        dfs.append(df)

    total_before = sum(len(df) for df in dfs)
    merged = merge_spans(dfs)
    merged = merged[["note_id", "start", "end", "mention", "source"]]

    print(f"\nTotal input spans: {total_before:,}")
    print(f"After merge: {len(merged):,}")

    # Source breakdown
    print("\nBy source:")
    for src, count in merged["source"].value_counts().items():
        print(f"  {src}: {count:,}")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.output, index=False)
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()



# # Merge ensemble + GLiNER spans
# python research/scripts/rule_based_methods/merge_spans_gliner_ensemble.py \
#     --inputs research/results/ahocorasick_output/ensemble_output_test/ensemble_spans_test.csv research/results/gliner_model_output/final_model_mentions_test.csv \
#     --output research/results/gliner_model_output/merged_gliner_ensemble_mentions_test.csv \
#     --strategy keep_all

# # With evaluation
# python research/scripts/rule_based_methods/merge_spans_gliner_ensemble.py \
#     --inputs research/results/gliner_model_output/final_model_mentions_test.csv research/results/ahocorasick_output/ensemble_output_test/ensemble_spans_test.csv \
#     --output research/results/gliner_model_output/merged_gliner_ensemble_mentions_test_v2.csv \
#     --strategy keep_all \
#     --eval-ann research/data/test_annotations.csv