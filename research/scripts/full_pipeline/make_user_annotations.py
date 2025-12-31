from pathlib import Path
import pandas as pd

IN_PATH = Path("research/results/concept_mapping/predictions_linked.csv")
OUT_PATH = Path("research/results/concept_mapping/user_annotations_top1.csv")

df = pd.read_csv(IN_PATH)

user_df = df[["note_id", "concept_id", "start", "end"]].copy()

# Ensure correct dtypes
user_df["note_id"] = user_df["note_id"].astype(str)
user_df["start"] = user_df["start"].astype(int)
user_df["end"] = user_df["end"].astype(int)
user_df["concept_id"] = user_df["concept_id"].astype(str)

user_df.to_csv(OUT_PATH, index=False)

print(f"Wrote {len(user_df)} rows to {OUT_PATH}")

# python research/scripts/full_pipeline/make_user_annotations.py