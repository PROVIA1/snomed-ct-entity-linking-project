#!/usr/bin/env python3
from pathlib import Path
import pandas as pd


RF2_ROOT = Path(
    "research/data/snomedgraph/"
    "SnomedCT_InternationalRF2_PRODUCTION_20251101T120000Z"
)

OUT_PATH = Path(
    "research/data/snomedgraph/terms.parquet"
)

LANG = "en"
ACTIVE_ONLY = True

# SNOMED description type IDs (for info / logging)
FSN_TYPE = "900000000000003001"
SYN_TYPE = "900000000000013009"


# -----------------------------
# HELPERS
# -----------------------------

def find_description_file(rf2_root: Path) -> Path:
    desc_files = sorted(rf2_root.rglob("*_Description_*.txt"))
    if not desc_files:
        raise FileNotFoundError(
            f"No '*_Description_*.txt' file found under {rf2_root}"
        )

    # Prefer English description file if multiple exist
    preferred = [
        p for p in desc_files
        if "full-en" in p.name.lower() or "_en_" in p.name.lower()
    ]
    return preferred[0] if preferred else desc_files[0]


# -----------------------------
# MAIN
# -----------------------------

def main():
    print(f"RF2 root: {RF2_ROOT}")
    print(f"Output path: {OUT_PATH}")

    if not RF2_ROOT.exists():
        raise FileNotFoundError(f"RF2 root does not exist: {RF2_ROOT}")

    desc_path = find_description_file(RF2_ROOT)
    print(f"Using Description file:\n  {desc_path}")

    # Load RF2 Description file
    df = pd.read_csv(
        desc_path,
        sep="\t",
        dtype=str,
        keep_default_na=False
    )

    # Required columns
    for col in ("conceptId", "term"):
        if col not in df.columns:
            raise ValueError(f"Missing required column '{col}'")

    # Filter active
    if ACTIVE_ONLY and "active" in df.columns:
        df = df[df["active"] == "1"]

    # Filter language
    if LANG and "languageCode" in df.columns:
        df = df[df["languageCode"] == LANG]

    # Keep minimal useful columns
    keep_cols = ["conceptId", "term"]
    if "typeId" in df.columns:
        keep_cols.append("typeId")

    df = df[keep_cols].copy()

    # Normalize column names
    df = df.rename(
        columns={
            "conceptId": "concept_id",
            "typeId": "desc_type_id",
        }
    )

    # Clean terms
    df["term"] = df["term"].astype(str).str.strip()
    df = df[df["term"] != ""]

    # Drop duplicates
    df = df.drop_duplicates(subset=["concept_id", "term"])

    print(f"Total rows (concept_id, term): {len(df):,}")

    if "desc_type_id" in df.columns:
        print("\nDescription type counts:")
        print(df["desc_type_id"].value_counts())

        if FSN_TYPE in set(df["desc_type_id"]):
            print(f"FSNs: {(df['desc_type_id'] == FSN_TYPE).sum():,}")
        if SYN_TYPE in set(df["desc_type_id"]):
            print(f"Synonyms: {(df['desc_type_id'] == SYN_TYPE).sum():,}")

    # Ensure output directory exists
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Save
    df.to_parquet(OUT_PATH, index=False)
    print(f"\nSaved terms to:\n  {OUT_PATH}")


if __name__ == "__main__":
    main()

#python research/scripts/concept_mapping/extract_terms.py


# #!/usr/bin/env python3
# from pathlib import Path
# import pandas as pd


# RF2_ROOT = Path(
#     "research/data/snomedgraph/"
#     "SnomedCT_InternationalRF2_PRODUCTION_20251101T120000Z"
# )

# OUT_PATH = Path(
#     "research/data/snomedgraph/terms.parquet"
# )

# LANG = "en"
# ACTIVE_ONLY = False  # Include inactive concepts for training annotations

# # SNOMED description type IDs (for info / logging)
# FSN_TYPE = "900000000000003001"
# SYN_TYPE = "900000000000013009"


# # -----------------------------
# # HELPERS
# # -----------------------------

# def find_description_file(rf2_root: Path) -> Path:
#     desc_files = sorted(rf2_root.rglob("*_Description_*.txt"))
#     if not desc_files:
#         raise FileNotFoundError(
#             f"No '*_Description_*.txt' file found under {rf2_root}"
#         )

#     # Prefer English description file if multiple exist
#     preferred = [
#         p for p in desc_files
#         if "full-en" in p.name.lower() or "_en_" in p.name.lower()
#     ]
#     return preferred[0] if preferred else desc_files[0]


# # -----------------------------
# # MAIN
# # -----------------------------

# def main():
#     print(f"RF2 root: {RF2_ROOT}")
#     print(f"Output path: {OUT_PATH}")

#     if not RF2_ROOT.exists():
#         raise FileNotFoundError(f"RF2 root does not exist: {RF2_ROOT}")

#     desc_path = find_description_file(RF2_ROOT)
#     print(f"Using Description file:\n  {desc_path}")

#     # Load RF2 Description file
#     df = pd.read_csv(
#         desc_path,
#         sep="\t",
#         dtype=str,
#         keep_default_na=False
#     )

#     # Required columns
#     for col in ("conceptId", "term"):
#         if col not in df.columns:
#             raise ValueError(f"Missing required column '{col}'")

#     # Filter active
#     if ACTIVE_ONLY and "active" in df.columns:
#         df = df[df["active"] == "1"]

#     # Filter language
#     if LANG and "languageCode" in df.columns:
#         df = df[df["languageCode"] == LANG]

#     # Keep minimal useful columns
#     keep_cols = ["conceptId", "term"]
#     if "typeId" in df.columns:
#         keep_cols.append("typeId")

#     df = df[keep_cols].copy()

#     # Normalize column names
#     df = df.rename(
#         columns={
#             "conceptId": "concept_id",
#             "typeId": "desc_type_id",
#         }
#     )

#     # Clean terms
#     df["term"] = df["term"].astype(str).str.strip()
#     df = df[df["term"] != ""]

#     # Drop duplicates
#     df = df.drop_duplicates(subset=["concept_id", "term"])

#     print(f"Total rows (concept_id, term): {len(df):,}")

#     if "desc_type_id" in df.columns:
#         print("\nDescription type counts:")
#         print(df["desc_type_id"].value_counts())

#         if FSN_TYPE in set(df["desc_type_id"]):
#             print(f"FSNs: {(df['desc_type_id'] == FSN_TYPE).sum():,}")
#         if SYN_TYPE in set(df["desc_type_id"]):
#             print(f"Synonyms: {(df['desc_type_id'] == SYN_TYPE).sum():,}")

#     # Ensure output directory exists
#     OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

#     # Save
#     df.to_parquet(OUT_PATH, index=False)
#     print(f"\nSaved terms to:\n  {OUT_PATH}")


# if __name__ == "__main__":
#     main()

# #python research/scripts/concept_mapping/extract_terms.py