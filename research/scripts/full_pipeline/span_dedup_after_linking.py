#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import pandas as pd


def overlaps(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
    s1, e1 = a
    s2, e2 = b
    return s1 < e2 and s2 < e1


def dedup_note(df_note: pd.DataFrame) -> pd.DataFrame:
    x = df_note.copy()

    x["start"] = x["start"].astype(int)
    x["end"] = x["end"].astype(int)

    x["_len"] = x["end"] - x["start"]
    x["_linked"] = x["concept_id"].notna() & (x["concept_id"].astype(str) != "")
    x["_cscore"] = pd.to_numeric(x["concept_score"], errors="coerce").fillna(float("-inf"))

    x = x.sort_values(
        by=["_linked", "_cscore", "_len", "start", "end"],
        # ascending=[False, False, False, True, True],
        ascending=[False, False, True, True, True], #preferer shorter spans
        kind="mergesort",
    ).reset_index(drop=True)

    kept_rows: List[int] = []
    kept_intervals: List[Tuple[int, int]] = []

    for idx, row in x.iterrows():
        s = int(row["start"])
        e = int(row["end"])
        if e <= s:
            continue
        interval = (s, e)
        if any(overlaps(interval, k) for k in kept_intervals):
            continue
        kept_rows.append(idx)
        kept_intervals.append(interval)

    out = x.loc[kept_rows].drop(columns=["_len", "_linked", "_cscore"], errors="ignore")
    return out.sort_values(by=["start", "end"], kind="mergesort")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    df = pd.read_csv(Path(args.inp), dtype={"note_id": str})

    df["start"] = pd.to_numeric(df["start"], errors="coerce")
    df["end"] = pd.to_numeric(df["end"], errors="coerce")
    df = df.dropna(subset=["start", "end"]).copy()
    df["start"] = df["start"].astype(int)
    df["end"] = df["end"].astype(int)

    before = len(df)
    parts = []

    for _, g in df.groupby("note_id", sort=False):
        parts.append(dedup_note(g))

    out_df = pd.concat(parts, ignore_index=True)
    out_df = out_df.sort_values(by=["note_id", "start", "end"], kind="mergesort").reset_index(drop=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out, index=False)

    after = len(out_df)
    print(f"Input rows:  {before}")
    print(f"Output rows: {after}")
    print(f"Removed:     {before - after}")
    print(f"Wrote: {args.out}")


if __name__ == "__main__":
    main()


# python research/scripts/full_pipeline/span_dedup_after_linking.py \
#   --in  research/results/full_pipeline/merged_gliner_ensemble_mentions_test__hybrid_linked_v2_cleaned.csv \
#   --out research/results/full_pipeline/merged_gliner_ensemble_mentions_test__hybrid_linked_v2_cleaned__dedup-post_linking_shorter.csv