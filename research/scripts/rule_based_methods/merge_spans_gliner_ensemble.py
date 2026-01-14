#!/usr/bin/env python3
"""
Merge span predictions from multiple spotters (ensemble, GLiNER, etc.)
"""

import argparse
from pathlib import Path
from typing import List
import pandas as pd


def normalize_mention_column(df: pd.DataFrame, path: str) -> pd.DataFrame:
    if "mention" in df.columns:
        df["mention"] = df["mention"].fillna("").astype(str)
    elif "text" in df.columns:
        df["mention"] = df["text"].fillna("").astype(str)
    else:
        raise ValueError(f"{path} must contain either 'mention' or 'text' column")
    return df



def merge_spans(
    dfs: List[pd.DataFrame],
    strategy: str = "keep_all"
) -> pd.DataFrame:
    """
    Merge span dataframes.
    
    strategy:
        keep_all - dedupe exact (note_id, start, end) only, keep overlaps
        keep_longest - for overlapping spans, keep longest
        keep_first - for overlapping spans, keep first source's span
    """
    all_spans = pd.concat(dfs, ignore_index=True)
    
    if all_spans.empty:
        return all_spans
    
    if strategy == "keep_all":
        merged = all_spans.drop_duplicates(subset=["note_id", "start", "end"])
        return merged.sort_values(["note_id", "start"]).reset_index(drop=True)
    
    elif strategy == "keep_longest":
        merged = all_spans.drop_duplicates(subset=["note_id", "start", "end"])
        
        results = []
        for note_id, group in merged.groupby("note_id"):
            spans = group.to_dict("records")
            # Sort by start, then longest first at same start
            spans.sort(key=lambda x: (x["start"], -(x["end"] - x["start"])))
            
            kept = []
            for span in spans:
                overlaps = any(
                    not (span["end"] <= k["start"] or k["end"] <= span["start"])
                    for k in kept
                )
                if not overlaps:
                    kept.append(span)
            results.extend(kept)
        
        out = pd.DataFrame(results).sort_values(["note_id", "start"]).reset_index(drop=True)
        if "__rank" in out.columns:
            out = out.drop(columns=["__rank"])
        return out
    
    elif strategy == "keep_first":
        merged = all_spans.drop_duplicates(subset=["note_id", "start", "end"])
        
        results = []
        for note_id, group in merged.groupby("note_id"):
            spans = group.to_dict("records")
            # Sort by source rank first, then start position
            spans.sort(key=lambda x: (x.get("__rank", 0), x["start"]))
            
            kept = []
            for span in spans:
                overlaps = any(
                    not (span["end"] <= k["start"] or k["end"] <= span["start"])
                    for k in kept
                )
                if not overlaps:
                    kept.append(span)
            results.extend(kept)
        
        out = pd.DataFrame(results).sort_values(["note_id", "start"]).reset_index(drop=True)
        if "__rank" in out.columns:
            out = out.drop(columns=["__rank"])
        return out
    
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


def main():
    parser = argparse.ArgumentParser(description="Merge span predictions from multiple sources")
    parser.add_argument("--inputs", nargs="+", required=True,
                        help="Input CSV files to merge")
    parser.add_argument("--output", type=str, required=True,
                        help="Output CSV path")
    parser.add_argument("--strategy", type=str, default="keep_all",
                        choices=["keep_all", "keep_longest", "keep_first"],
                        help="Merge strategy")
    parser.add_argument("--eval-ann", type=str, default=None,
                        help="Gold annotations CSV for evaluation")
    args = parser.parse_args()
    
    print(f"\nMerging {len(args.inputs)} span files")
    print(f"Strategy: {args.strategy}")
    
    required_cols = {"note_id", "start", "end"}
    
    # Load inputs
    dfs = []
    for i, path in enumerate(args.inputs):
        df = pd.read_csv(path)

        # Validate columns
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"{path} missing columns: {missing}")

        # Normalize mention/text -> mention
        df = normalize_mention_column(df, path)

        empty = (df["mention"].str.strip().str.len() == 0).sum()
        print(f"  Empty mentions: {empty}")

        # Remove empty mentions
        df = df[df["mention"].str.strip().str.len() > 0]



        # Add source if not present
        if "source" not in df.columns:
            source_name = Path(path).stem
            df["source"] = source_name

        # Add rank for keep_first ordering
        df["__rank"] = i

        # Keep only what we need (+ __rank for strategy)
        df = df[["note_id", "start", "end", "mention", "source", "__rank"]]

        print(f"  [{i}] {path}: {len(df):,} spans")
        dfs.append(df)

    
    total_before = sum(len(df) for df in dfs)
    
    # Merge
    merged = merge_spans(dfs, strategy=args.strategy)

    # Final schema
    if "__rank" in merged.columns:
        merged = merged.drop(columns=["__rank"])

    merged = merged[["note_id", "start", "end", "mention", "source"]]

    
    print(f"\nTotal input spans:  {total_before:,}")
    print(f"After merge:        {len(merged):,}")
    print(f"Removed:            {total_before - len(merged):,}")
    
    # Source breakdown
    if "source" in merged.columns:
        print("\nBy source:")
        for src, count in merged["source"].value_counts().items():
            print(f"  {src}: {count:,}")
    
    # Save
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.output, index=False)
    print(f"\nSaved to {args.output}")
    
    # Evaluate if gold provided
    if args.eval_ann:
        from ahocorasick_spotter import evaluate_spans
        gold = pd.read_csv(args.eval_ann)
        evaluate_spans(merged, gold)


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