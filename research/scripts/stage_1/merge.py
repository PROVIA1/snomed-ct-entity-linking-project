#!/usr/bin/env python3
"""
Merge span predictions from multiple sources and deduplicate.
"""

import argparse
from pathlib import Path
from typing import List, Tuple
import pandas as pd


def normalize_mention_column(df: pd.DataFrame, path: str) -> pd.DataFrame:
    if "mention" in df.columns:
        df["mention"] = df["mention"].fillna("").astype(str)
    elif "text" in df.columns:
        df["mention"] = df["text"].fillna("").astype(str)
    else:
        raise ValueError(f"{path} must have 'mention' or 'text' column")

    if "graph_type" not in df.columns:
        df["graph_type"] = ""
    else:
        df["graph_type"] = df["graph_type"].fillna("").astype(str)

    return df


def merge_spans(dfs: List[pd.DataFrame]) -> pd.DataFrame:
    all_spans = pd.concat(dfs, ignore_index=True)
    if all_spans.empty:
        return all_spans
    return all_spans.sort_values(["note_id", "start"]).reset_index(drop=True)


def dedup_longest_wins(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """Remove overlapping spans, keep longest. Returns (kept_df, removed_count)."""
    if df.empty:
        return df, 0

    df = df.copy()
    df["start"] = df["start"].astype(int)
    df["end"] = df["end"].astype(int)
    df["_len"] = df["end"] - df["start"]

    kept_parts = []
    removed = 0

    for _, group in df.groupby("note_id", sort=False):
        spans = group.sort_values(
            by=["_len", "start", "end"],
            ascending=[False, True, True],
            kind="mergesort"
        ).reset_index(drop=True)

        kept_rows = []
        kept_intervals = []

        for idx, row in spans.iterrows():
            s, e = int(row["start"]), int(row["end"])
            if e <= s:
                continue

            overlaps = any(s < ke and ks < e for ks, ke in kept_intervals)
            if overlaps:
                removed += 1
            else:
                kept_rows.append(idx)
                kept_intervals.append((s, e))

        kept_parts.append(spans.loc[kept_rows])

    kept_df = pd.concat(kept_parts, ignore_index=True)
    kept_df = kept_df.drop(columns=["_len"], errors="ignore")
    kept_df = kept_df.sort_values(["note_id", "start", "end"], kind="mergesort").reset_index(drop=True)

    return kept_df, removed


def main():
    parser = argparse.ArgumentParser(description="Merge and deduplicate span predictions")
    parser.add_argument("--inputs", nargs="+", required=True, help="Input CSVs")
    parser.add_argument("--output", type=str, required=True, help="Output CSV")
    args = parser.parse_args()

    print(f"\nMerging {len(args.inputs)} files")

    required_cols = {"note_id", "start", "end"}

    dfs = []
    for i, path in enumerate(args.inputs):
        df = pd.read_csv(path)

        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"{path} missing columns: {missing}")

        df = normalize_mention_column(df, path)

        empty = (df["mention"].str.strip().str.len() == 0).sum()
        if empty > 0:
            print(f"  Removing {empty} empty mentions from {Path(path).name}")
        df = df[df["mention"].str.strip().str.len() > 0]

        if "source" not in df.columns:
            df["source"] = Path(path).stem

        df = df[["note_id", "start", "end", "mention", "graph_type", "source"]]
        print(f"  [{i}] {Path(path).name}: {len(df):,} spans")
        dfs.append(df)

    total_before = sum(len(df) for df in dfs)
    merged = merge_spans(dfs)

    print(f"\nTotal input: {total_before:,}")
    print(f"After merge: {len(merged):,}")

    # Dedup overlapping spans
    merged, removed = dedup_longest_wins(merged)
    print(f"After dedup: {len(merged):,} (removed {removed:,} overlaps)")

    print("\nBy source:")
    for src, count in merged["source"].value_counts().items():
        print(f"  {src}: {count:,}")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.output, index=False)
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
