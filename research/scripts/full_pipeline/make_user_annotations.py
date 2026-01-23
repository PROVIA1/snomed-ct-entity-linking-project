from pathlib import Path
import argparse
import pandas as pd


def main(in_path: Path, out_path: Path):
    df = pd.read_csv(in_path)

    user_df = df[["note_id", "concept_id", "start", "end"]].copy()

    # Ensure correct dtypes
    user_df["note_id"] = user_df["note_id"].astype(str)
    user_df["start"] = user_df["start"].astype(int)
    user_df["end"] = user_df["end"].astype(int)
    user_df["concept_id"] = user_df["concept_id"].astype(str)

    user_df.to_csv(out_path, index=False)

    print(f"Wrote {len(user_df)} rows to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extract user annotation columns from predictions CSV"
    )

    parser.add_argument(
        "--in-path",
        type=Path,
        default=Path("research/results/concept_mapping/predictions_linked.csv"),
        help="Path to input CSV file",
    )

    parser.add_argument(
        "--out-path",
        type=Path,
        default=Path("research/results/concept_mapping/user_annotations_top1.csv"),
        help="Path to output CSV file",
    )

    args = parser.parse_args()

    main(args.in_path, args.out_path)


# python research/scripts/full_pipeline/make_user_annotations.py

# python research/scripts/full_pipeline/make_user_annotations.py \
#   --in-path research/results/finetuned/test_mention_predictions-v2-cleaned__linked.csv \
#   --out-path research/results/concept_mapping/user_annotations_test_mention_predictions-v2-cleaned_top1.csv

# python research/scripts/full_pipeline/make_user_annotations.py \
#   --in-path research/results/gliner_short_v2/test_predictions_final_only_vote1_linked_hybrid.csv \
#   --out-path research/results/gliner_short_v2/test_predictions_final_only_vote1_linked_hybrid_user_annotations_top1.csv