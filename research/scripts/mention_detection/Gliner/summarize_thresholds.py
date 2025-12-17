#!/usr/bin/env python3
import os, json, glob, re
import pandas as pd

def extract_threshold(path, payload):
    if "threshold" in payload:
        return payload["threshold"]
    m = re.search(r"thr_([0-9]*\.?[0-9]+)", os.path.basename(path))
    return float(m.group(1)) if m else None

def main():
    pattern = "research/results/gliner_model_output/nervaluate_thr_*.json"
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise SystemExit(f"No files matched: {pattern}")

    rows = []
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            payload = json.load(f)

        thr = extract_threshold(p, payload)

        results = payload.get("nervaluate", {}).get("results", {})
        overall = results.get("overall", {})

        row = {
            "threshold": thr,
            "f1_strict": overall.get("strict", {}).get("f1"),
            "f1_exact": overall.get("exact", {}).get("f1"),
            "f1_partial": overall.get("partial", {}).get("f1"),
            "f1_ent_type": overall.get("ent_type", {}).get("f1"),
            "file": p,
        }
        rows.append(row)

    df = pd.DataFrame(rows).sort_values("threshold")
    out_csv = "research/results/gliner_model_output/threshold_summary.csv"
    df.to_csv(out_csv, index=False)

    print(df.to_string(index=False))
    print(f"\nSaved {out_csv}")

if __name__ == "__main__":
    main()
