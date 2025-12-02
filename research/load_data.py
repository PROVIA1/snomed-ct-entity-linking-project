"""
Data loading utilities for SNOMED-CT Entity Linking Project
"""

import pandas as pd
from pathlib import Path


def load_mimic_notes(data_dir="research/data"):
    """Load MIMIC-IV clinical notes"""
    file_path = Path(data_dir) / "mimic-iv_notes_training_set.csv"
    return pd.read_csv(file_path)


def load_train_annotations(data_dir="research/data"):
    """Load training annotations"""
    file_path = Path(data_dir) / "train_annotations.csv"
    return pd.read_csv(file_path)


if __name__ == "__main__":
    # Example usage
    mimic_notes = load_mimic_notes()
    train_annotations = load_train_annotations()
    
    print(f"Loaded {len(mimic_notes)} MIMIC notes")
    print(f"Loaded {len(train_annotations)} annotations")
    
    print("\nMIMIC Notes columns:", mimic_notes.columns.tolist())
    print("Annotations columns:", train_annotations.columns.tolist())