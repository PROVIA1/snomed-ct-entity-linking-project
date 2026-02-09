"""
Data processing module for clinical NER finetuning with GatorTron.

Handles:
- Text preprocessing and tokenization
- BIO tagging for span detection
- Dataset creation and chunking for large documents
- SNOMED CT concept-to-type mapping generation
"""

import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm import tqdm


# =============================================================================
# SNOMED CT Mapping Generation (previously in prepare_snomed_mappings.py)
# =============================================================================

def create_mappings_from_pkl(pkl_path: Path, output_dir: Path):
    """
    Create JSON mappings from existing concept_to_entity_type.pkl file.
    """
    print(f"Loading concept mappings from: {pkl_path}")
    with open(pkl_path, 'rb') as f:
        concept_to_type = pickle.load(f)

    print(f"Loaded {len(concept_to_type)} concept mappings")

    type_to_concepts = {
        "procedure": {},
        "finding": {},
        "body structure": {},
    }

    for concept_id, entity_type in concept_to_type.items():
        if entity_type in type_to_concepts:
            type_to_concepts[entity_type][concept_id] = 1

    type_short_names = {
        "procedure": "proc",
        "finding": "find",
        "body structure": "body",
    }

    output_dir.mkdir(parents=True, exist_ok=True)

    for full_name, short_name in type_short_names.items():
        concepts = type_to_concepts[full_name]
        output_path = output_dir / f"{short_name}_sctid_syn.json"
        with open(output_path, 'w') as f:
            json.dump(concepts, f)
        print(f"Saved {len(concepts):,} {full_name} concepts to: {output_path}")

    return type_to_concepts


def create_mappings_from_snomed(snomed_dir: Path, output_dir: Path):
    """
    Create JSON mappings from SNOMED CT RF2 release files.
    """
    print(f"Loading SNOMED CT from: {snomed_dir}")

    # Find the Snapshot directory
    snapshot_dir = None
    for subdir in snomed_dir.glob("**/Snapshot"):
        if subdir.is_dir():
            snapshot_dir = subdir
            break

    if snapshot_dir is None:
        raise FileNotFoundError(f"No Snapshot directory found in {snomed_dir}")

    concept_file = list(snapshot_dir.glob("Terminology/sct2_Concept_*.txt"))[0]
    desc_file = list(snapshot_dir.glob("Terminology/sct2_Description_*.txt"))[0]

    print(f"Loading concepts from: {concept_file}")
    concepts_df = pd.read_csv(concept_file, sep='\t', dtype=str)
    concepts_df = concepts_df[concepts_df['active'] == '1']

    print(f"Loading descriptions from: {desc_file}")
    desc_df = pd.read_csv(desc_file, sep='\t', dtype=str)
    desc_df = desc_df[desc_df['active'] == '1']

    merged = pd.merge(
        concepts_df,
        desc_df,
        left_on='id',
        right_on='conceptId',
        how='inner'
    )[['id_x', 'term', 'typeId']].rename(
        columns={'id_x': 'concept_id', 'term': 'concept_name', 'typeId': 'name_type'}
    )

    merged = merged[merged['name_type'] == '900000000000003001']  # Preferred Terms only

    merged['hierarchy'] = merged['concept_name'].str.extract(r'\(([^()]+)\)$')
    merged = merged[merged.hierarchy.notnull()].reset_index(drop=True)

    print(f"Found {len(merged)} concepts with hierarchy")

    hierarchy_to_toplevel = {
        "procedure": "procedure",
        "regime/therapy": "procedure",
        "body structure": "body structure",
        "morphologic abnormality": "body structure",
        "cell structure": "body structure",
        "finding": "finding",
        "disorder": "finding",
    }

    type_to_concepts = {
        "procedure": {},
        "finding": {},
        "body structure": {},
    }

    for _, row in merged.iterrows():
        concept_id = row['concept_id']
        hierarchy = row['hierarchy'].lower().strip() if pd.notna(row['hierarchy']) else ''

        for fine_type, top_type in hierarchy_to_toplevel.items():
            if fine_type.lower() == hierarchy:
                type_to_concepts[top_type][concept_id] = 1
                break

    type_short_names = {
        "procedure": "proc",
        "finding": "find",
        "body structure": "body",
    }

    output_dir.mkdir(parents=True, exist_ok=True)

    for full_name, short_name in type_short_names.items():
        concepts = type_to_concepts[full_name]
        output_path = output_dir / f"{short_name}_sctid_syn.json"
        with open(output_path, 'w') as f:
            json.dump(concepts, f)
        print(f"Saved {len(concepts):,} {full_name} concepts to: {output_path}")

    return type_to_concepts


def ensure_snomed_mappings(sctid_syn_dir: Path, pkl_path: Path = None, snomed_dir: Path = None):
    """
    Ensure SNOMED CT mapping JSON files exist, creating them if necessary.

    Args:
        sctid_syn_dir: Output directory for JSON files
        pkl_path: Path to concept_to_entity_type.pkl (optional)
        snomed_dir: Path to SNOMED CT RF2 release (optional)

    Returns:
        True if mappings exist or were created successfully
    """
    sctid_syn_dir = Path(sctid_syn_dir)
    required_files = ["proc_sctid_syn.json", "find_sctid_syn.json", "body_sctid_syn.json"]

    # Check if all files exist
    if all((sctid_syn_dir / f).exists() for f in required_files):
        return True

    print("SNOMED CT mapping files not found, generating...")

    # Try pkl file first
    if pkl_path and Path(pkl_path).exists():
        create_mappings_from_pkl(Path(pkl_path), sctid_syn_dir)
        return True

    # Try SNOMED CT RF2 files (explicit path)
    if snomed_dir and Path(snomed_dir).exists():
        create_mappings_from_snomed(Path(snomed_dir), sctid_syn_dir)
        return True

    # Try default SNOMED RF2 location (run from project root)
    default_snomed = Path("research/data/snomedgraph/SnomedCT_InternationalRF2_PRODUCTION_20251101T120000Z")
    if default_snomed.exists():
        create_mappings_from_snomed(default_snomed, sctid_syn_dir)
        return True

    # Try pkl file if provided
    if pkl_path and Path(pkl_path).exists():
        create_mappings_from_pkl(Path(pkl_path), sctid_syn_dir)
        return True

    raise FileNotFoundError(
        f"Cannot create SNOMED CT mappings. Please provide either:\n"
        f"  - concept_to_entity_type.pkl file\n"
        f"  - SNOMED CT RF2 release directory\n"
        f"Expected output dir: {sctid_syn_dir}"
    )


# =============================================================================
# Data Loading and Processing
# =============================================================================

def load_sctid_syn(sctid_syn_path: Path):
    """Load SNOMED CT concept IDs from JSON file."""
    with open(sctid_syn_path, "r") as f:
        data = json.load(f)
        return set(map(int, data.keys()))


def add_concept_class(ann_df, sctid_syn_dir: Path, auto_generate: bool = True):
    """
    Add concept class (proc/find/body) to annotations based on SNOMED CT hierarchy.

    Annotations with concept IDs not in the 3 main categories are filtered out.
    This keeps only the entity types relevant for clinical NER: procedure, finding, body structure.

    Args:
        ann_df: Annotations DataFrame with concept_id column
        sctid_syn_dir: Directory containing (or to create) the JSON mapping files
        auto_generate: If True, auto-generate JSON files if they don't exist
    """
    sctid_syn_dir = Path(sctid_syn_dir)

    # Auto-generate mapping files if they don't exist
    if auto_generate:
        ensure_snomed_mappings(sctid_syn_dir)

    p_cids = load_sctid_syn(sctid_syn_dir / "proc_sctid_syn.json")
    p_cids.add(71388002)  # Special procedure code
    f_cids = load_sctid_syn(sctid_syn_dir / "find_sctid_syn.json")
    b_cids = load_sctid_syn(sctid_syn_dir / "body_sctid_syn.json")

    snomed_class = []
    for i, r in ann_df.iterrows():
        cid = r.concept_id
        if cid in p_cids:
            label = "proc"
        elif cid in b_cids:
            label = "body"
        elif cid in f_cids:
            label = "find"
        else:
            label = None  # Unknown concept - will be filtered out
        snomed_class.append(label)

    ann_df["cls"] = snomed_class

    # Filter out annotations with unknown concept types
    original_count = len(ann_df)
    ann_df = ann_df[ann_df["cls"].notna()].copy()
    filtered_count = original_count - len(ann_df)

    if filtered_count > 0:
        print(f"Filtered out {filtered_count} annotations with unknown concept types "
              f"(keeping {len(ann_df)} annotations with proc/find/body types)")

    return ann_df


def resolve_overlapping_spans(spans):
    """
    Resolve overlapping entity spans by keeping the longest span.

    When two spans overlap, the longer one takes priority. If same length,
    the one that appears first (by start position) wins.

    Args:
        spans: List of (entity_start, entity_end, label) tuples

    Returns:
        List of non-overlapping spans
    """
    if not spans:
        return []

    # Sort by start position, then by length (longer first for same start)
    spans = sorted(spans, key=lambda x: (x[0], -(x[1] - x[0])))

    resolved = []
    for span in spans:
        start, end, label = span

        # Check if this span overlaps with any already accepted span
        has_overlap = False
        for accepted_start, accepted_end, _label in resolved:
            # Check overlap: spans overlap if start < other_end AND end > other_start
            if start < accepted_end and end > accepted_start:
                has_overlap = True
                break

        if not has_overlap:
            resolved.append(span)

    return resolved


def get_labels_overlap(starts, ends, spans, resolve_conflicts=True):
    """
    Convert character offsets to sequence labels in BIO format.

    Uses overlap-based labeling: a token is labeled if it overlaps with an entity span.
    This is more robust than bisect-based labeling when entities start/end mid-token.

    Args:
        starts: Array of token start character positions
        ends: Array of token end character positions
        spans: List of (entity_start, entity_end, label) tuples
        resolve_conflicts: If True, resolve overlapping entities by keeping longest

    Returns:
        List of BIO labels for each token

    Note for inference/decoding:
        When converting predicted BIO labels back to character spans, you MUST use
        the tokenizer's offset_mapping to get accurate character positions. Do NOT
        reconstruct spans by joining token text - this will cause boundary errors.
    """
    labels = ["O"] * len(starts)

    if not spans:
        return labels

    # Resolve overlapping entities if requested
    if resolve_conflicts:
        spans = resolve_overlapping_spans(spans)

    # Sort by start position for consistent processing
    spans = sorted(spans)

    for entity_start, entity_end, label in spans:
        first_token_idx = None

        for i, (tok_start, tok_end) in enumerate(zip(starts, ends)):
            # Check if token overlaps with entity span
            # Overlap exists if: token_start < entity_end AND token_end > entity_start
            if tok_start < entity_end and tok_end > entity_start:
                if first_token_idx is None:
                    # First overlapping token gets B- tag
                    labels[i] = f"B-{label}"
                    first_token_idx = i
                else:
                    # Subsequent overlapping tokens get I- tag
                    labels[i] = f"I-{label}"

    return labels


class Labeler:
    """
    Handles text preprocessing and label generation for NER.
    """

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def preprocess_text(self, note_ann_df, text):
        """
        Preprocess text and generate token-level BIO labels.

        NOTE: We do NOT modify the text before tokenization to preserve
        character offsets from annotations. The tokenizer handles special
        characters appropriately.
        """
        # Extract entity spans from annotations
        char_spans = []
        for _, r in note_ann_df.iterrows():
            span = [r.start, r.end, r.cls]
            char_spans.append(span)

        # Tokenize with offset mapping (no text modification!)
        encoded = self.tokenizer(
            text,
            add_special_tokens=False,
            truncation=False,
            return_offsets_mapping=True
        )
        input_ids = encoded["input_ids"]
        off = np.array(encoded["offset_mapping"])

        if len(off) == 0:
            return text, input_ids, []

        starts = off[:, 0]
        ends = off[:, 1]

        # Use overlap-based labeling for robust span detection
        labels = get_labels_overlap(starts, ends, char_spans)
        return text, input_ids, labels


def convert_labels_tokens(tokenizer, note_df, ann_df, show_progress=True):
    """
    Convert all notes to tokenized format with BIO labels.
    """
    preproc = Labeler(tokenizer)

    agg = ann_df.groupby("note_id")
    anns = {}
    for note_id, r in tqdm(agg, desc="Grouping annotations", disable=not show_progress):
        anns[note_id] = r

    res = defaultdict(list)
    for i, r in tqdm(note_df.iterrows(), total=len(note_df), desc="Processing notes", disable=not show_progress):
        note_id = r.note_id
        text = r.text
        ann_note_df = anns[note_id]
        try:
            t, i, l = preproc.preprocess_text(ann_note_df, text)
            res["note_id"].append(note_id)
            res["text"].append(t)
            res["input_ids"].append(i)
            res["labels"].append(l)
            res["fold"].append(r.fold)
        except Exception as e:
            print(f"Error processing note {note_id}: {e}")

    tdf = pd.DataFrame(res)
    return tdf


def parallel_convert_labels_tokens(tokenizer, note_df, ann_df, n_jobs=4):
    """
    Parallel version of convert_labels_tokens for faster processing.
    """
    from joblib import Parallel, delayed

    # Split DataFrame properly (np.array_split loses DataFrame type)
    chunk_size = len(note_df) // n_jobs + 1
    note_chunks = [note_df.iloc[i:i+chunk_size] for i in range(0, len(note_df), chunk_size)]

    ann_df_gg = ann_df.groupby("note_id")
    ann_df_dict = {k: v for k, v in ann_df_gg}
    ann_chunks = []
    for chunk in note_chunks:
        note_ids = chunk["note_id"].tolist()
        # Handle case where note_id might not have annotations
        ann_dfs = [ann_df_dict[nid] for nid in note_ids if nid in ann_df_dict]
        if ann_dfs:
            ann_chunk = pd.concat(ann_dfs)
        else:
            ann_chunk = pd.DataFrame(columns=ann_df.columns)
        ann_chunks.append(ann_chunk)

    print(f"Processing {len(note_df)} notes in {n_jobs} parallel workers...")
    res = Parallel(n_jobs=n_jobs)(
        delayed(convert_labels_tokens)(tokenizer, note_chunk, ann_chunk, show_progress=False)
        for note_chunk, ann_chunk in zip(note_chunks, ann_chunks)
    )
    tdf = pd.concat(res)
    return tdf


class ChunkedDataset(Dataset):
    """
    Dataset that chunks long documents into overlapping fixed-length segments.

    Uses overlapping windows to prevent entities at chunk boundaries from being
    split, which improves recall for span detection.

    For large models like GatorTron, we need to carefully manage sequence length
    to stay within memory constraints.

    Note for inference:
        When using overlapping chunks at inference time, predictions from
        overlapping regions should be merged. Common strategies:
        - Take predictions from the chunk where the span is most "centered"
        - Union all predicted spans, then deduplicate by IoU threshold
        - Average logits in overlapping regions before argmax
    """

    # Label mappings for NER
    LABEL2ID = {
        "O": 0,
        "B-find": 1,
        "I-find": 2,
        "B-proc": 3,
        "I-proc": 4,
        "B-body": 5,
        "I-body": 6,
    }

    def __init__(
        self,
        tokenizer,
        fold,
        df: pd.DataFrame,
        max_len: int = 512,
        stride: int = 128,
        repeat: int = 1
    ):
        """
        Args:
            tokenizer: HuggingFace tokenizer
            fold: Fold number(s) to include (int or list of ints)
            df: DataFrame with input_ids and labels columns
            max_len: Maximum sequence length including special tokens
            stride: Step size between chunks (smaller = more overlap)
                    Default 128 = 75% overlap for max_len=512
            repeat: Number of times to repeat the dataset
        """
        self.label2id = self.LABEL2ID
        self.id2label = {v: k for k, v in self.label2id.items()}
        self.tokenizer = tokenizer
        self.repeat = repeat
        self.max_len = max_len
        self.stride = stride

        # Filter by fold
        if fold is not None:
            if isinstance(fold, int):
                df = df[df.fold == fold]
            elif isinstance(fold, list):
                df = df[df.fold.isin(fold)]

        # Chunk documents into overlapping segments
        _max_len = max_len - 2  # Reserve space for [CLS] and [SEP]
        chunked_rows = []

        for _, row in df.iterrows():
            ids = row["input_ids"]
            labels = row["labels"]
            doc_len = len(ids)

            if doc_len <= _max_len:
                # Document fits in single chunk
                chunked_rows.append({
                    "fold": row["fold"],
                    "ids": ids,
                    "labels": labels,
                    "chunk_start": 0,
                    "doc_len": doc_len,
                })
            else:
                # Create overlapping chunks with specified stride
                for start in range(0, doc_len, stride):
                    end = min(start + _max_len, doc_len)

                    # Adjust start if we're at the end to ensure full window
                    if end == doc_len and end - start < _max_len:
                        start = max(0, doc_len - _max_len)

                    chunked_rows.append({
                        "fold": row["fold"],
                        "ids": ids[start:end],
                        "labels": labels[start:end],
                        "chunk_start": start,
                        "doc_len": doc_len,
                    })

                    # Stop if we've reached the end
                    if end == doc_len:
                        break

        self.df = pd.DataFrame(chunked_rows)
        overlap_pct = (1 - stride / _max_len) * 100
        print(f"Chunked into {len(self.df)} segments "
              f"(max_len={max_len}, stride={stride}, overlap={overlap_pct:.0f}%)")

    def __len__(self):
        return len(self.df) * self.repeat

    def __getitem__(self, idx):
        if idx >= self.__len__():
            raise IndexError

        idx = idx % len(self.df)
        row = self.df.iloc[idx]
        input_ids = row["ids"]
        label_str = row["labels"]

        # Convert string labels to integer IDs
        labels_int = [self.label2id[l] for l in label_str]

        # Add special tokens
        labels_int = [-100] + labels_int + [-100]
        input_ids = [self.tokenizer.cls_token_id] + input_ids + [self.tokenizer.sep_token_id]
        attention_mask = [1] * len(input_ids)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels_int, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }


class PreprocessedDataset(Dataset):
    """
    Alternative dataset that handles variable-length documents with random cropping
    during training.
    """

    LABEL2ID = {
        "O": 0,
        "B-find": 1,
        "I-find": 2,
        "B-proc": 3,
        "I-proc": 4,
        "B-body": 5,
        "I-body": 6,
    }

    def __init__(
        self,
        cfg,
        tokenizer,
        df: pd.DataFrame,
        train: bool = False,
        fold=None,
        repeat: int = 1,
    ):
        self.cfg = cfg
        self.label2id = self.LABEL2ID
        self.id2label = {v: k for k, v in self.label2id.items()}
        self.tokenizer = tokenizer
        self.repeat = repeat
        self.train = train

        # Filter by fold
        if fold is not None:
            if isinstance(fold, int):
                df = df[df.fold == fold]
            elif isinstance(fold, list):
                df = df[df.fold.isin(fold)]

        self.df = df

        # For validation, split long documents
        if not self.train:
            res = []
            for _, r in df.iterrows():
                input_ids = r.input_ids
                label_str = r.labels
                # Split into halves for validation
                mid = len(input_ids) // 2
                input_ids1 = input_ids[:mid]
                label_str1 = label_str[:mid]
                input_ids2 = input_ids[mid:]
                label_str2 = label_str[mid:]
                res.append([r.note_id, r.text, input_ids1, label_str1, r.fold])
                res.append([r.note_id, r.text, input_ids2, label_str2, r.fold])
            self.df = pd.DataFrame(res)
            self.df.columns = ["note_id", "text", "input_ids", "labels", "fold"]

        print(f"Dataset len: {len(self.df)}")
        print(f"Average token len: {self.df.input_ids.apply(len).mean():.1f}")

    def __len__(self):
        return len(self.df) * self.repeat

    def __getitem__(self, idx):
        if idx >= self.__len__():
            raise IndexError

        idx = idx % len(self.df)
        _, text, input_ids, label_str, _ = self.df.iloc[idx]

        max_len = self.cfg.max_len - 2

        # Handle sequences longer than max_len
        if len(input_ids) > max_len:
            if self.train:
                # Random crop during training
                offset = np.random.randint(0, len(input_ids) - max_len)
            else:
                # Take from start during validation
                offset = 0

            input_ids = input_ids[offset : offset + max_len]
            label_str = label_str[offset : offset + max_len]

        # Convert labels and add special tokens
        labels_int = [self.label2id[l] for l in label_str]
        labels_int = [-100] + labels_int + [-100]
        input_ids = [self.tokenizer.cls_token_id] + input_ids + [self.tokenizer.sep_token_id]
        attention_mask = [1] * len(input_ids)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels_int, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }
