#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import pandas as pd


def pick_non_overlapping_longest(
    df_note: pd.DataFrame,
    start_col: str,
    end_col: str,
) -> pd.DataFrame:
    spans = df_note.copy()

    spans[start_col] = spans[start_col].astype(int)
    spans[end_col] = spans[end_col].astype(int)

    spans["_len"] = spans[end_col] - spans[start_col]

    spans = spans.sort_values(
        by=["_len", start_col, end_col],
        ascending=[False, True, True],
        kind="mergesort",
    ).reset_index(drop=True)

    kept_rows: List[int] = []
    kept_intervals: List[Tuple[int, int]] = []

    def overlaps(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
        s1, e1 = a
        s2, e2 = b
        return s1 < e2 and s2 < e1

    for idx, row in spans.iterrows():
        s = int(row[start_col])
        e = int(row[end_col])
        if e <= s:
            continue

        interval = (s, e)
        if any(overlaps(interval, k) for k in kept_intervals):
            continue

        kept_rows.append(idx)
        kept_intervals.append(interval)

    out = spans.loc[kept_rows].drop(columns=["_len"], errors="ignore")
    out = out.sort_values(by=[start_col, end_col], kind="mergesort")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--note-col", default="note_id")
    ap.add_argument("--start-col", default="start")
    ap.add_argument("--end-col", default="end")
    ap.add_argument("--keep-touching", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(Path(args.inp), dtype={args.note_col: str})

    df[args.start_col] = pd.to_numeric(df[args.start_col], errors="coerce")
    df[args.end_col] = pd.to_numeric(df[args.end_col], errors="coerce")
    df = df.dropna(subset=[args.start_col, args.end_col]).copy()

    df[args.start_col] = df[args.start_col].astype(int)
    df[args.end_col] = df[args.end_col].astype(int)

    if args.keep_touching:
        df["_end2"] = df[args.end_col] + 1
        end_col_for_logic = "_end2"
    else:
        end_col_for_logic = args.end_col

    before = len(df)
    parts = []

    for _, g in df.groupby(args.note_col, sort=False):
        parts.append(
            pick_non_overlapping_longest(
                g,
                start_col=args.start_col,
                end_col=end_col_for_logic,
            )
        )

    out_df = pd.concat(parts, ignore_index=True)

    if "_end2" in out_df.columns:
        out_df = out_df.drop(columns=["_end2"])

    out_df = out_df.sort_values(
        by=[args.note_col, args.start_col, args.end_col],
        kind="mergesort",
    ).reset_index(drop=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out, index=False)

    after = len(out_df)
    print(f"Input rows:  {before}")
    print(f"Output rows: {after}")
    print(f"Removed:     {before - after}")
    print(f"Wrote: {args.out}")


if __name__ == "__main__":
    main()


# python research/scripts/rule_based_methods/dedup_spans_keep_longest.py \
#   --in research/results/full_pipeline/merged_gliner_ensemble_mentions_test__hybrid_linked.csv\
#   --out research/results/full_pipeline/merged_gliner_ensemble_mentions_test__hybrid_linked_span_deduped.csv 
