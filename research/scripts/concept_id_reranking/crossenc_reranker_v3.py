#!/usr/bin/env python3
"""
Cross-encoder reranker v3 - Concept reranking with CLASS WEIGHTING for macro IoU

New in v3:
- Inverse frequency class weighting to balance rare vs common concepts
- Optimizes for macro IoU by giving rare concepts higher training weight
- Configurable alpha parameter (0=uniform, 0.5=sqrt inverse, 1=full inverse)

Inherited from v2:
- NO_MATCH option: model can abstain if no candidate is appropriate
- Listwise ranking with InfoNCE loss (all candidates + NO_MATCH compete)
- Uses retrieval score as additional signal
- Label smoothing and mention normalization

Output columns:
- concept_id: best concept (empty if no_match=True)
- no_match: True if model thinks no candidate is correct
- no_match_score: probability of NO_MATCH option
"""

from __future__ import annotations

import argparse
import os
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import spacy
import torch
import torch.nn.functional as F
from torch.amp import autocast, GradScaler
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup


# Section headers for MIMIC notes
SECTION_HEADERS = [
    "past medical history:", "allergies:", "history of present illness:",
    "physical exam:", "attending:", "major surgical or invasive procedure:",
    "family history:", "discharge disposition:", "discharge condition:",
    "discharge instructions:", "social history:", "chief complaint:",
    "pertinent results:", "discharge medications:", "medications on admission:",
    "discharge diagnosis:", "followup instructions:", "brief hospital course:",
    "impression:", "assessment and plan:",
]

FSN_TYPE = "900000000000003001"
SYN_TYPE = "900000000000013009"


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def safe_int(x, default=0) -> int:
    try:
        return int(x)
    except Exception:
        return default


def split_pipe(s: Optional[str]) -> List[str]:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return []
    return str(s).split("|") if str(s) else []


def clamp_str(s: Optional[str], max_len: int = 2000) -> str:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    s = str(s)
    return s[:max_len] if len(s) > max_len else s


def normalize_concept_id(cid) -> str:
    """Normalize concept ID to string, handling float/int/str formats.

    Handles cases like:
    - "123456789" -> "123456789"
    - 123456789 -> "123456789"
    - 123456789.0 -> "123456789"
    - "1.23456789e+08" -> "123456789"
    """
    if cid is None or (isinstance(cid, float) and np.isnan(cid)):
        return ""
    s = str(cid).strip()
    # Handle scientific notation and float format (e.g., "1.23e+08" or "123.0")
    if 'e' in s.lower() or s.endswith('.0'):
        try:
            s = str(int(float(s)))
        except (ValueError, OverflowError):
            pass
    return s


def normalize_mention(text: Optional[str]) -> str:
    """Normalize mention text for consistent handling.

    Ensures identical mentions are treated consistently by:
    - Converting to lowercase
    - Collapsing multiple whitespace to single space
    - Stripping leading/trailing whitespace
    """
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    s = str(text).lower()
    s = re.sub(r"\s+", " ", s).strip()
    return s


def compute_class_weights(
    concept_ids: List[str],
    alpha: float = 0.5,
    smooth: float = 1.0,
) -> Dict[str, float]:
    """Compute inverse frequency weights for concepts to balance macro IoU.

    Args:
        concept_ids: List of all gold concept IDs in training set
        alpha: Weighting strength (0=uniform, 0.5=sqrt inverse, 1=full inverse)
            - alpha=0: All concepts weighted equally (standard training)
            - alpha=0.5: Moderate rebalancing (common choice)
            - alpha=1.0: Full inverse frequency (strong rebalancing)
        smooth: Smoothing factor to avoid extreme weights for very rare concepts

    Returns:
        Dict mapping concept_id to its weight (normalized to mean=1)
    """
    from collections import Counter

    freq = Counter(concept_ids)
    weights = {}
    for cid, count in freq.items():
        # Inverse frequency with smoothing: weight = 1 / (count + smooth) ^ alpha
        weights[cid] = 1.0 / ((count + smooth) ** alpha)

    # Normalize so mean weight = 1.0 (preserves loss scale)
    if weights:
        mean_weight = sum(weights.values()) / len(weights)
        weights = {k: v / mean_weight for k, v in weights.items()}

    return weights


def load_sentence_splitter():
    nlp = spacy.blank("en")
    nlp.add_pipe("sentencizer")
    return nlp


class NoteContextCache:
    """Cache sentence boundaries and section positions per note to avoid re-parsing."""

    def __init__(self, nlp, note_text: Dict[str, str]):
        self.nlp = nlp
        self.note_text = note_text
        self._sentence_cache: Dict[str, List[Tuple[int, int, str]]] = {}  # note_id -> [(start, end, text), ...]
        self._section_cache: Dict[str, List[Tuple[int, str]]] = {}  # note_id -> [(pos, section_name), ...]

    def _ensure_cached(self, note_id: str):
        """Parse note and cache sentence/section boundaries if not already cached."""
        if note_id in self._sentence_cache:
            return

        text = self.note_text.get(note_id, "")
        if not text:
            self._sentence_cache[note_id] = []
            self._section_cache[note_id] = []
            return

        # Cache sentence boundaries
        doc = self.nlp(text)
        self._sentence_cache[note_id] = [
            (sent.start_char, sent.end_char, sent.text.strip())
            for sent in doc.sents
        ]

        # Cache section positions
        text_lower = text.lower()
        sections = []
        for header in SECTION_HEADERS:
            pos = 0
            while True:
                pos = text_lower.find(header, pos)
                if pos == -1:
                    break
                sections.append((pos, header.rstrip(":")))
                pos += 1
        sections.sort()  # Sort by position
        self._section_cache[note_id] = sections

    def get_sentence_context(self, note_id: str, start: int, end: int, window: int = 200) -> str:
        """Get sentence containing the mention, with fallback to window."""
        self._ensure_cached(note_id)

        # Find sentence containing the span
        for sent_start, sent_end, sent_text in self._sentence_cache.get(note_id, []):
            if sent_start <= start and end <= sent_end:
                return sent_text

        # Fallback: window around mention
        text = self.note_text.get(note_id, "")
        if not text:
            return ""
        left = max(0, start - window)
        right = min(len(text), end + window)
        return text[left:right].strip()

    def get_section(self, note_id: str, offset: int) -> str:
        """Extract section name for a given offset using cached boundaries."""
        self._ensure_cached(note_id)

        best_section = "unknown"
        sections = self._section_cache.get(note_id, [])

        # Binary search could be used here, but linear is fine for typical note sizes
        for pos, section_name in sections:
            if pos <= offset:
                best_section = section_name
            else:
                break

        return best_section


def get_sentence_context(nlp, text: str, start: int, end: int, window: int = 200) -> str:
    """Get sentence containing the mention, with fallback to window. (Legacy, non-cached version)"""
    if not text:
        return ""

    doc = nlp(text)
    for sent in doc.sents:
        if sent.start_char <= start and end <= sent.end_char:
            return sent.text.strip()

    # Fallback: window around mention
    left = max(0, start - window)
    right = min(len(text), end + window)
    return text[left:right].strip()


def extract_section(text: str, offset: int) -> str:
    """Extract section name for a given offset. (Legacy, non-cached version)"""
    if not text:
        return "unknown"

    # Find all section headers before this offset
    best_section = "unknown"
    best_pos = -1

    text_lower = text.lower()
    for header in SECTION_HEADERS:
        pos = text_lower.rfind(header, 0, offset)
        if pos > best_pos:
            best_pos = pos
            best_section = header.rstrip(":")

    return best_section


class ConceptStore:
    """Load concept info from terms parquet."""

    def __init__(self, parquet_path: str, max_synonyms: int = 20, display_synonyms: int = 10):
        """
        Args:
            parquet_path: Path to terms parquet file
            max_synonyms: Maximum synonyms to store per concept
            display_synonyms: Maximum synonyms to show in model input
        """
        self.display_synonyms = display_synonyms

        df = pd.read_parquet(parquet_path)
        df["concept_id"] = df["concept_id"].astype(str)
        df["term"] = df["term"].astype(str)

        if "desc_type_id" not in df.columns:
            df["desc_type_id"] = ""

        # FSN (Fully Specified Name) - only from SNOMED
        fsn_df = df[df["desc_type_id"] == FSN_TYPE].drop_duplicates(subset=["concept_id"])
        self.fsn: Dict[str, str] = dict(zip(fsn_df["concept_id"], fsn_df["term"]))

        # Semantic tags
        self.tags: Dict[str, str] = {}
        if "semantic_tag" in df.columns:
            tag_df = df.dropna(subset=["semantic_tag"]).drop_duplicates(subset=["concept_id"])
            self.tags = dict(zip(tag_df["concept_id"], tag_df["semantic_tag"].astype(str)))

        # Synonyms - include ALL non-FSN terms (SNOMED synonyms, athena_omop, train_data, etc.)
        # This captures desc_type_id values like: 900000000000013009, athena_syn, surface_form_aug, etc.
        syn_df = df[df["desc_type_id"] != FSN_TYPE].drop_duplicates(subset=["concept_id", "term"])
        self.synonyms: Dict[str, List[str]] = {}
        for cid, g in syn_df.groupby("concept_id"):
            terms = [t.strip() for t in g["term"].tolist() if t.strip()][:max_synonyms]
            self.synonyms[cid] = terms

        # Preferred term (FSN or first synonym)
        self.pref: Dict[str, str] = {}
        for cid in df["concept_id"].unique():
            self.pref[cid] = self.fsn.get(cid) or (self.synonyms.get(cid, [""])[0] if self.synonyms.get(cid) else "")

    def get_text(self, concept_id: str) -> str:
        """Get concept description for cross-encoder input."""
        cid = str(concept_id)
        pref = clamp_str(self.pref.get(cid), 256)
        fsn = clamp_str(self.fsn.get(cid), 256)
        tag = clamp_str(self.tags.get(cid), 64)
        syns = self.synonyms.get(cid, [])[:self.display_synonyms]

        parts = []
        if pref:
            parts.append(pref)
        if fsn and fsn != pref:
            parts.append(f"({fsn})")
        if tag:
            parts.append(f"[{tag}]")
        if syns:
            parts.append(f"Synonyms: {'; '.join(syns)}")

        return " ".join(parts)[:512]


def build_input(mention: str, context: str, section: str,
                candidate_text: str, retrieval_score: float = 0.0) -> str:
    """Build cross-encoder input text."""
    mention = clamp_str(mention, 128)
    context = clamp_str(context, 512)
    section = clamp_str(section, 64)
    candidate_text = clamp_str(candidate_text, 512)

    return (
        f"Section: {section}\n"
        f"Context: {context}\n"
        f"Mention: {mention}\n"
        f"Score: {retrieval_score:.3f}\n"
        f"Candidate: {candidate_text}"
    )


def build_no_match_input(mention: str, context: str, section: str) -> str:
    """Build input for NO_MATCH option (none of the candidates are correct)."""
    mention = clamp_str(mention, 128)
    context = clamp_str(context, 512)
    section = clamp_str(section, 64)

    return (
        f"Section: {section}\n"
        f"Context: {context}\n"
        f"Mention: {mention}\n"
        f"Score: 0.000\n"
        f"Candidate: No suitable concept"
    )


@dataclass
class RankingExample:
    """One mention with all its candidates."""
    note_id: str           # for proper train/val splitting
    mention: str
    context: str
    section: str
    candidates: List[str]  # concept IDs
    scores: List[float]    # retrieval scores
    gold_idx: int          # index of correct candidate (-1 if not in list)
    gold_concept_id: str = ""  # gold concept ID for class weighting


class RankingDataset(Dataset):
    """Dataset for listwise ranking with NO_MATCH option and class weighting."""

    def __init__(
        self,
        examples: List[RankingExample],
        concept_store: ConceptStore,
        tokenizer,
        max_len: int = 256,
        max_candidates: int = 20,
        include_no_match: bool = True,
        concept_weights: Optional[Dict[str, float]] = None,
    ):
        # Keep ALL examples - NO_MATCH handles cases where gold not in candidates
        self.examples = examples
        self.concept_store = concept_store
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.max_candidates = max_candidates
        self.include_no_match = include_no_match
        self.concept_weights = concept_weights or {}

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]

        # Truncate candidates (leave room for NO_MATCH if enabled)
        max_real = self.max_candidates - 1 if self.include_no_match else self.max_candidates
        candidates = list(ex.candidates[:max_real])
        scores = list(ex.scores[:max_real])

        # Determine gold index - handle truncation properly
        if ex.gold_idx >= 0 and ex.gold_idx < len(candidates):
            # Gold is in truncated candidates
            gold_idx = ex.gold_idx
        elif ex.gold_idx >= 0 and ex.gold_idx < len(ex.candidates):
            # Gold was truncated - swap it into last real slot to avoid false NO_MATCH
            gold_cid = ex.candidates[ex.gold_idx]
            gold_score = ex.scores[ex.gold_idx] if ex.gold_idx < len(ex.scores) else 0.0
            if len(candidates) >= max_real:
                # Replace last candidate with gold
                candidates[-1] = gold_cid
                scores[-1] = gold_score
                gold_idx = len(candidates) - 1
            else:
                # Append gold
                candidates.append(gold_cid)
                scores.append(gold_score)
                gold_idx = len(candidates) - 1
        else:
            # Gold truly not in original candidates -> NO_MATCH is correct
            gold_idx = len(candidates)  # NO_MATCH index (last position)

        # Build input texts for each candidate
        texts = []
        for cid, score in zip(candidates, scores):
            text = build_input(
                mention=ex.mention,
                context=ex.context,
                section=ex.section,
                candidate_text=self.concept_store.get_text(cid),
                retrieval_score=score,
            )
            texts.append(text)

        # Add NO_MATCH as last candidate
        if self.include_no_match:
            texts.append(build_no_match_input(
                mention=ex.mention,
                context=ex.context,
                section=ex.section,
            ))

        num_candidates = len(texts)

        # Tokenize all candidates (including NO_MATCH)
        encoded = self.tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        )

        # Get weight for this example's gold concept (default to 1.0)
        weight = self.concept_weights.get(ex.gold_concept_id, 1.0)

        return {
            "input_ids": encoded["input_ids"],  # [num_cands, seq_len]
            "attention_mask": encoded["attention_mask"],
            "gold_idx": gold_idx,
            "num_candidates": num_candidates,
            "weight": weight,
        }


def collate_fn(batch):
    """Collate function that handles variable number of candidates and class weights."""
    # Find max candidates in batch
    max_cands = max(b["num_candidates"] for b in batch)
    batch_size = len(batch)
    seq_len = batch[0]["input_ids"].shape[1]

    # Pad to same number of candidates
    input_ids = torch.zeros(batch_size, max_cands, seq_len, dtype=torch.long)
    attention_mask = torch.zeros(batch_size, max_cands, seq_len, dtype=torch.long)
    gold_idxs = torch.zeros(batch_size, dtype=torch.long)
    mask = torch.zeros(batch_size, max_cands, dtype=torch.bool)  # True = valid candidate
    weights = torch.zeros(batch_size, dtype=torch.float)  # Class weights

    for i, b in enumerate(batch):
        n = b["num_candidates"]
        input_ids[i, :n] = b["input_ids"]
        attention_mask[i, :n] = b["attention_mask"]
        gold_idxs[i] = b["gold_idx"]
        mask[i, :n] = True
        weights[i] = b["weight"]

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "gold_idxs": gold_idxs,
        "mask": mask,
        "weights": weights,
    }


def compute_loss(model, batch, device, label_smoothing: float = 0.0, use_weights: bool = False):
    """Compute InfoNCE loss over candidates with detailed metrics (returns counts for proper averaging).

    Args:
        model: The cross-encoder model
        batch: Batch of data from DataLoader
        device: Device to run on
        label_smoothing: Label smoothing factor (0.0 = no smoothing, 0.1 = typical value)
            Helps prevent overconfident predictions and improves calibration.
        use_weights: Whether to apply per-example class weights for macro IoU optimization
    """
    input_ids = batch["input_ids"].to(device)  # [B, C, L]
    attention_mask = batch["attention_mask"].to(device)
    gold_idxs = batch["gold_idxs"].to(device)  # [B]
    mask = batch["mask"].to(device)  # [B, C]
    weights = batch["weights"].to(device)  # [B]

    B, C, L = input_ids.shape

    # Flatten for model
    input_ids = input_ids.view(B * C, L)
    attention_mask = attention_mask.view(B * C, L)

    # Get scores
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits  # [B*C, 1]
    logits = logits.view(B, C).squeeze(-1)  # [B, C]

    # Mask invalid candidates with large negative value (use -1e4 for fp16 compatibility)
    logits = logits.masked_fill(~mask, -1e4)

    # InfoNCE loss: softmax over candidates, cross-entropy with gold
    # Label smoothing prevents overconfident predictions and improves calibration
    if use_weights:
        # Per-example weighted loss for class balancing (optimizes macro IoU)
        per_example_loss = F.cross_entropy(
            logits, gold_idxs, label_smoothing=label_smoothing, reduction='none'
        )
        loss = (per_example_loss * weights).mean()
    else:
        # Standard mean loss
        loss = F.cross_entropy(logits, gold_idxs, label_smoothing=label_smoothing)

    # Overall accuracy
    preds = logits.argmax(dim=1)

    # Detailed metrics: NO_MATCH is last valid index per example
    num_valid = mask.sum(dim=1)  # [B]
    no_match_idx = num_valid - 1  # NO_MATCH is always last

    # Gold is NO_MATCH if gold_idx equals no_match_idx
    gold_is_no_match = (gold_idxs == no_match_idx)
    pred_is_no_match = (preds == no_match_idx)
    gold_in_cands_mask = ~gold_is_no_match

    # Return COUNTS instead of means for proper averaging across batches
    counts = {
        "n_total": B,
        "n_correct": int((preds == gold_idxs).sum().item()),
        "n_gold_in_cands": int(gold_in_cands_mask.sum().item()),
        "n_gold_in_cands_correct": int((preds[gold_in_cands_mask] == gold_idxs[gold_in_cands_mask]).sum().item()) if gold_in_cands_mask.any() else 0,
        "n_gold_no_match": int(gold_is_no_match.sum().item()),
        "n_gold_no_match_pred_no_match": int(pred_is_no_match[gold_is_no_match].sum().item()) if gold_is_no_match.any() else 0,
        "n_pred_no_match": int(pred_is_no_match.sum().item()),
        "n_pred_no_match_gold_no_match": int(gold_is_no_match[pred_is_no_match].sum().item()) if pred_is_no_match.any() else 0,
    }

    return loss, counts


def load_examples(
    linked_df: pd.DataFrame,
    gold_df: pd.DataFrame,
    note_context_cache: NoteContextCache,
    topk: int = 20,
) -> List[RankingExample]:
    """Load ranking examples from linked predictions.

    Args:
        linked_df: DataFrame with linked predictions (must have concept_candidates column)
        gold_df: DataFrame with gold annotations
        note_context_cache: Cached note context (sentences/sections) for efficient lookup
        topk: Maximum number of candidates to consider
    """

    # Merge with gold
    gold_df = gold_df.rename(columns={"concept_id": "gold_concept_id"})
    merged = linked_df.merge(
        gold_df[["note_id", "start", "end", "gold_concept_id"]],
        on=["note_id", "start", "end"],
        how="inner",  # Only keep spans with gold labels
    )

    examples = []
    for _, row in tqdm(merged.iterrows(), total=len(merged), desc="Loading examples"):
        note_id = str(row["note_id"])
        start = safe_int(row["start"])
        end = safe_int(row["end"])

        # Get candidates and scores - normalize concept IDs to handle format mismatches
        raw_candidates = split_pipe(row.get("concept_candidates", ""))[:topk]
        candidates = [normalize_concept_id(c) for c in raw_candidates]
        scores_str = split_pipe(row.get("candidate_scores", ""))[:topk]
        scores = [float(s) if s else 0.0 for s in scores_str]

        # Pad scores if needed
        while len(scores) < len(candidates):
            scores.append(0.0)

        if not candidates:
            continue

        # Normalize gold concept ID for comparison
        gold_cid = normalize_concept_id(row["gold_concept_id"])
        gold_idx = candidates.index(gold_cid) if gold_cid in candidates else -1

        # Get context using cached parsing - use mention_raw to avoid data leakage
        mention_raw = clamp_str(row.get("mention_raw") or row.get("mention", ""), 128)
        mention = normalize_mention(mention_raw)  # Normalize for consistent handling
        context = note_context_cache.get_sentence_context(note_id, start, end)
        section = note_context_cache.get_section(note_id, start)

        examples.append(RankingExample(
            note_id=note_id,
            mention=mention,
            context=context,
            section=section,
            candidates=candidates,
            scores=scores,
            gold_idx=gold_idx,
            gold_concept_id=gold_cid,  # For class weighting
        ))

    return examples


def train(args):
    seed_everything(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Load data
    linked = pd.read_csv(args.linked, dtype={"note_id": str, "concept_candidates": str, "concept_id": str})
    gold = pd.read_csv(args.gold, dtype={"note_id": str, "concept_id": str})
    notes = pd.read_csv(args.notes, dtype={"note_id": str, "text": str})
    note_text = dict(zip(notes["note_id"], notes["text"]))

    print(f"Linked rows: {len(linked):,}")
    print(f"Gold rows: {len(gold):,}")

    # Create cached context parser (avoids re-parsing notes for each mention)
    nlp = load_sentence_splitter()
    note_context_cache = NoteContextCache(nlp, note_text)
    examples = load_examples(linked, gold, note_context_cache, topk=args.topk)

    # Report statistics
    gold_in_cands = sum(1 for e in examples if e.gold_idx >= 0)
    no_match_cases = len(examples) - gold_in_cands
    print(f"Total examples: {len(examples):,}")
    print(f"  - Gold in candidates: {gold_in_cands:,} ({gold_in_cands/len(examples):.1%})")
    print(f"  - NO_MATCH cases: {no_match_cases:,} ({no_match_cases/len(examples):.1%})")

    # Split by note_id (proper split to avoid data leakage)
    unique_note_ids = list(set(e.note_id for e in examples))
    random.shuffle(unique_note_ids)
    val_size = int(len(unique_note_ids) * args.val_split)
    val_notes = set(unique_note_ids[:val_size])

    train_examples = [e for e in examples if e.note_id not in val_notes]
    val_examples = [e for e in examples if e.note_id in val_notes]

    train_no_match = sum(1 for e in train_examples if e.gold_idx < 0)
    val_no_match = sum(1 for e in val_examples if e.gold_idx < 0)
    print(f"Train: {len(train_examples):,} (NO_MATCH: {train_no_match:,})")
    print(f"Val: {len(val_examples):,} (NO_MATCH: {val_no_match:,})")

    # Compute class weights for macro IoU optimization
    use_class_weights = args.class_weight_alpha > 0
    concept_weights = None
    if use_class_weights:
        train_concept_ids = [e.gold_concept_id for e in train_examples]
        concept_weights = compute_class_weights(
            train_concept_ids,
            alpha=args.class_weight_alpha,
            smooth=1.0,
        )
        # Report weight statistics
        weight_values = list(concept_weights.values())
        print(f"Class weighting: alpha={args.class_weight_alpha}")
        print(f"  Weight range: [{min(weight_values):.3f}, {max(weight_values):.3f}]")
        print(f"  Weight mean: {np.mean(weight_values):.3f}")
        print(f"  Unique concepts: {len(concept_weights):,}")

    # Load model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=1).to(device)

    concept_store = ConceptStore(args.terms, max_synonyms=20)

    train_ds = RankingDataset(
        train_examples, concept_store, tokenizer, args.max_len, args.topk,
        include_no_match=True, concept_weights=concept_weights
    )
    val_ds = RankingDataset(
        val_examples, concept_store, tokenizer, args.max_len, args.topk,
        include_no_match=True, concept_weights=concept_weights
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, collate_fn=collate_fn)

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total_steps = args.epochs * len(train_loader)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps,
    )

    # Mixed precision training (fp16) for faster training on GPU
    use_fp16 = args.fp16 and torch.cuda.is_available()
    scaler = GradScaler("cuda") if use_fp16 else None
    if use_fp16:
        print("Using mixed precision training (fp16)")

    # Label smoothing for better calibration
    if args.label_smoothing > 0:
        print(f"Using label smoothing: {args.label_smoothing}")
    print("Mention normalization: enabled (lowercase + whitespace normalization)")

    best_val_acc = 0.0
    best_path = os.path.join(args.out_dir, "best")

    def compute_metrics_from_counts(counts: Dict[str, int]) -> Dict[str, float]:
        """Compute final metrics from accumulated counts."""
        n = counts["n_total"]
        return {
            "acc": counts["n_correct"] / n if n > 0 else 0.0,
            "acc_gold_in_cands": (
                counts["n_gold_in_cands_correct"] / counts["n_gold_in_cands"]
                if counts["n_gold_in_cands"] > 0 else 0.0
            ),
            "no_match_recall": (
                counts["n_gold_no_match_pred_no_match"] / counts["n_gold_no_match"]
                if counts["n_gold_no_match"] > 0 else 0.0
            ),
            "no_match_precision": (
                counts["n_pred_no_match_gold_no_match"] / counts["n_pred_no_match"]
                if counts["n_pred_no_match"] > 0 else 0.0
            ),
            "abstention_rate": counts["n_pred_no_match"] / n if n > 0 else 0.0,
        }

    for epoch in range(1, args.epochs + 1):
        # Train
        model.train()
        train_loss_sum = 0.0
        train_counts = {
            "n_total": 0, "n_correct": 0, "n_gold_in_cands": 0, "n_gold_in_cands_correct": 0,
            "n_gold_no_match": 0, "n_gold_no_match_pred_no_match": 0, "n_pred_no_match": 0, "n_pred_no_match_gold_no_match": 0,
        }

        for batch in tqdm(train_loader, desc=f"Epoch {epoch} train"):
            optimizer.zero_grad()

            # Mixed precision forward pass
            if use_fp16:
                with autocast("cuda"):
                    loss, counts = compute_loss(
                        model, batch, device, args.label_smoothing,
                        use_weights=use_class_weights
                    )
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss, counts = compute_loss(
                    model, batch, device, args.label_smoothing,
                    use_weights=use_class_weights
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()

            train_loss_sum += loss.item() * counts["n_total"]  # weighted by batch size
            for k in train_counts:
                train_counts[k] += counts[k]

        train_loss = train_loss_sum / train_counts["n_total"] if train_counts["n_total"] > 0 else 0.0
        train_metrics = compute_metrics_from_counts(train_counts)

        # Validate
        model.eval()
        val_loss_sum = 0.0
        val_counts = {
            "n_total": 0, "n_correct": 0, "n_gold_in_cands": 0, "n_gold_in_cands_correct": 0,
            "n_gold_no_match": 0, "n_gold_no_match_pred_no_match": 0, "n_pred_no_match": 0, "n_pred_no_match_gold_no_match": 0,
        }

        with torch.no_grad():
            for batch in val_loader:
                loss, counts = compute_loss(model, batch, device, args.label_smoothing)
                val_loss_sum += loss.item() * counts["n_total"]
                for k in val_counts:
                    val_counts[k] += counts[k]

        val_loss = val_loss_sum / val_counts["n_total"] if val_counts["n_total"] > 0 else 0.0
        val_metrics = compute_metrics_from_counts(val_counts)

        print(f"Epoch {epoch}:")
        print(f"  Train: loss={train_loss:.4f} acc={train_metrics['acc']:.4f} "
              f"acc_gold={train_metrics['acc_gold_in_cands']:.4f} abstain={train_metrics['abstention_rate']:.2%}")
        print(f"  Val:   loss={val_loss:.4f} acc={val_metrics['acc']:.4f} "
              f"acc_gold={val_metrics['acc_gold_in_cands']:.4f} abstain={val_metrics['abstention_rate']:.2%}")
        print(f"         NO_MATCH: prec={val_metrics['no_match_precision']:.4f} rec={val_metrics['no_match_recall']:.4f}")
        print(f"         Counts: total={val_counts['n_total']} gold_in_cands={val_counts['n_gold_in_cands']} gold_no_match={val_counts['n_gold_no_match']}")

        # Use acc_gold_in_cands for model selection (accuracy on real concept prediction)
        if val_metrics["acc_gold_in_cands"] > best_val_acc:
            best_val_acc = val_metrics["acc_gold_in_cands"]
            model.save_pretrained(best_path)
            tokenizer.save_pretrained(best_path)
            print(f"  Saved best model (val_acc_gold={best_val_acc:.4f})")

    print(f"\nTraining done. Best val_acc_gold_in_cands: {best_val_acc:.4f}")
    print(f"Best model saved to: {best_path}")


@torch.no_grad()
def predict(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Load data
    linked = pd.read_csv(args.linked, dtype={"note_id": str, "concept_candidates": str, "concept_id": str})
    notes = pd.read_csv(args.notes, dtype={"note_id": str, "text": str})
    note_text = dict(zip(notes["note_id"], notes["text"]))

    # Create cached context parser (avoids re-parsing notes for each mention)
    nlp = load_sentence_splitter()
    note_context_cache = NoteContextCache(nlp, note_text)
    concept_store = ConceptStore(args.terms, max_synonyms=20)

    # Load model
    tokenizer = AutoTokenizer.from_pretrained(args.ckpt)
    model = AutoModelForSequenceClassification.from_pretrained(args.ckpt).to(device)
    model.eval()

    # Phase 1: Preprocess all rows and build input texts
    print("Phase 1: Building input texts...")
    preprocessed = []  # List of (row_info, candidates, texts, no_match_idx) or None for empty rows
    empty_rows = []  # Rows with no candidates

    for _, row in tqdm(linked.iterrows(), total=len(linked), desc="Preprocessing"):
        note_id = str(row["note_id"])
        start = safe_int(row["start"])
        end = safe_int(row["end"])

        # Normalize concept IDs to handle format mismatches (float, scientific notation)
        raw_candidates = split_pipe(row.get("concept_candidates", ""))[:args.topk]
        candidates = [normalize_concept_id(c) for c in raw_candidates]
        scores_str = split_pipe(row.get("candidate_scores", ""))[:args.topk]
        scores = [float(s) if s else 0.0 for s in scores_str]

        # Pad scores to match candidates length
        while len(scores) < len(candidates):
            scores.append(0.0)

        if not candidates:
            # Normalize mention for consistency with preprocessed rows
            mention_raw = clamp_str(row.get("mention_raw") or row.get("mention", ""), 128)
            empty_rows.append({
                "note_id": note_id,
                "start": start,
                "end": end,
                "mention": normalize_mention(mention_raw),
                "concept_id": "",
                "concept_score": None,
                "no_match": True,
                "no_match_score": 1.0,
                "concept_candidates": "",
                "candidate_scores": "",
            })
            continue

        # Get context using cached parsing - use mention_raw to avoid data leakage
        mention_raw = clamp_str(row.get("mention_raw") or row.get("mention", ""), 128)
        mention = normalize_mention(mention_raw)  # Normalize for consistent handling
        context = note_context_cache.get_sentence_context(note_id, start, end)
        section = note_context_cache.get_section(note_id, start)

        # Build inputs for real candidates
        texts = []
        for cid, score in zip(candidates, scores):
            texts.append(build_input(
                mention=mention,
                context=context,
                section=section,
                candidate_text=concept_store.get_text(cid),
                retrieval_score=score,
            ))

        # Add NO_MATCH option
        no_match_idx = len(texts)
        texts.append(build_no_match_input(mention, context, section))

        preprocessed.append({
            "note_id": note_id,
            "start": start,
            "end": end,
            "mention": mention,
            "candidates": candidates,
            "texts": texts,
            "no_match_idx": no_match_idx,
        })

    # Phase 2: Batched inference
    print(f"Phase 2: Batched inference on {len(preprocessed):,} rows (batch_size={args.inference_batch})...")
    inference_batch_size = args.inference_batch

    out_rows = list(empty_rows)  # Start with empty rows

    # Process in batches by flattening texts and tracking boundaries
    for batch_start in tqdm(range(0, len(preprocessed), inference_batch_size), desc="Inference"):
        batch_items = preprocessed[batch_start:batch_start + inference_batch_size]

        # Flatten all texts from this batch
        all_texts = []
        boundaries = []  # (start_idx, end_idx, no_match_idx_within_item) for each item
        for item in batch_items:
            start_idx = len(all_texts)
            all_texts.extend(item["texts"])
            end_idx = len(all_texts)
            boundaries.append((start_idx, end_idx, item["no_match_idx"]))

        # Tokenize and run model
        encoded = tokenizer(
            all_texts,
            padding=True,
            truncation=True,
            max_length=args.max_len,
            return_tensors="pt",
        ).to(device)

        all_logits = model(**encoded).logits.squeeze(-1).cpu()  # [total_texts]

        # Process each item's logits
        for item, (start_idx, end_idx, no_match_idx) in zip(batch_items, boundaries):
            logits = all_logits[start_idx:end_idx]
            probs = F.softmax(logits, dim=0).numpy()

            # Check if NO_MATCH is top-ranked AND above confidence threshold
            no_match_prob = float(probs[no_match_idx])
            best_idx = int(np.argmax(probs))
            is_no_match = (best_idx == no_match_idx) and (no_match_prob > args.no_match_threshold)

            # Rerank only real candidates (exclude NO_MATCH from ranking)
            real_probs = probs[:no_match_idx]
            real_probs_sum = real_probs.sum()
            if real_probs_sum > 0:
                real_probs = real_probs / real_probs_sum
            ranked_indices = np.argsort(-real_probs)
            ranked_cids = [item["candidates"][i] for i in ranked_indices]
            ranked_scores = [float(real_probs[i]) for i in ranked_indices]

            out_rows.append({
                "note_id": item["note_id"],
                "start": item["start"],
                "end": item["end"],
                "mention": item["mention"],
                "concept_id": ranked_cids[0] if not is_no_match else "",
                "concept_score": ranked_scores[0] if not is_no_match else None,
                "no_match": is_no_match,
                "no_match_score": no_match_prob,
                "concept_candidates": "|".join(ranked_cids),
                "candidate_scores": "|".join(f"{s:.4f}" for s in ranked_scores),
            })

    out_df = pd.DataFrame(out_rows)
    out_df.to_csv(args.out, index=False)
    print(f"Wrote: {args.out} ({len(out_df):,} rows)")


def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="cmd", required=True)

    # Train
    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--linked", required=True, help="Linked predictions CSV")
    train_parser.add_argument("--gold", required=True, help="Gold annotations CSV")
    train_parser.add_argument("--notes", required=True, help="Notes CSV")
    train_parser.add_argument("--terms", required=True, help="Terms parquet")
    train_parser.add_argument("--out_dir", required=True, help="Output directory")
    train_parser.add_argument("--model", default="microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext")
    train_parser.add_argument("--topk", type=int, default=20)
    train_parser.add_argument("--max_len", type=int, default=256)
    train_parser.add_argument("--batch", type=int, default=8)
    train_parser.add_argument("--lr", type=float, default=2e-5)
    train_parser.add_argument("--epochs", type=int, default=5)
    train_parser.add_argument("--val_split", type=float, default=0.1)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--fp16", action="store_true", help="Use mixed precision training (fp16)")
    train_parser.add_argument("--label_smoothing", type=float, default=0.1,
                              help="Label smoothing factor (0.0=none, 0.1=typical). Prevents overconfident predictions.")
    train_parser.add_argument("--class_weight_alpha", type=float, default=0.5,
                              help="Class weighting alpha for macro IoU optimization. "
                                   "0=uniform (standard), 0.5=sqrt inverse (moderate), 1.0=full inverse (strong). "
                                   "Higher values give more weight to rare concepts.")

    # Predict
    pred_parser = subparsers.add_parser("predict")
    pred_parser.add_argument("--linked", required=True, help="Linked predictions CSV")
    pred_parser.add_argument("--notes", required=True, help="Notes CSV")
    pred_parser.add_argument("--terms", required=True, help="Terms parquet")
    pred_parser.add_argument("--ckpt", required=True, help="Model checkpoint")
    pred_parser.add_argument("--out", required=True, help="Output CSV")
    pred_parser.add_argument("--topk", type=int, default=20)
    pred_parser.add_argument("--max_len", type=int, default=256)
    pred_parser.add_argument("--inference_batch", type=int, default=32,
                             help="Number of rows to process in parallel during inference")
    pred_parser.add_argument("--no_match_threshold", type=float, default=0.5,
                             help="Only predict no_match if no_match_score > threshold")

    args = parser.parse_args()

    if args.cmd == "train":
        train(args)
    else:
        predict(args)


if __name__ == "__main__":
    main()


# Training:
# python research/scripts/concept_id_reranking/crossenc_reranker_v2.py train   \
# --linked research/results/pred_test/mentions_train_gold_linked_meanpool.csv   \
# --gold research/data/train_annotations_cleaned.csv   \   
# --notes research/data/mimic-iv_notes_training_set.csv  \ 
# --terms research/data/snomedgraph/terms.parquet   \
# --out_dir research/models/reranker_v2   \
# --topk 20   \
# --batch 4   \
# --epochs 5

# Basic prediction (same as v2):
# python research/scripts/concept_id_reranking/crossenc_reranker_v3.py predict \
#   --linked research/results/pred_test/test_linked.csv \
#   --notes research/data/mimic-iv_notes_test_set.csv \
#   --terms research/data/snomedgraph/terms.parquet \
#   --ckpt research/models/reranker_v2/best \
#   --out research/results/pred_test/test_reranked.csv




# Training with class weighting for macro IoU:
# python research/scripts/concept_id_reranking/crossenc_reranker_v3.py train \
#   --linked research/results/pred_test/mentions_train_gold_linked_meanpool.csv \
#   --gold research/data/train_annotations_cleaned.csv \
#   --notes research/data/mimic-iv_notes_training_set.csv \
#   --terms research/data/snomedgraph/terms_with_mention_indexed_output_meanpool.parquet \
#   --out_dir research/models/reranker_v4 \
#   --label_smoothing 0.1 \
#   --class_weight_alpha 0.5 \
#   --fp16 \
#   --batch 4 \
#   --epochs 5

# Prediction:
# python research/scripts/concept_id_reranking/crossenc_reranker_v3.py predict \
#   --linked research/results/pred_test/merged_gliner_dict_final_linked_meanpool.csv \
#   --notes research/data/mimic-iv_notes_test_set.csv \
#   --terms research/data/snomedgraph/terms_with_mention_indexed_output_meanpool.parquet \
#   --ckpt research/models/reranker_v4/best \
#   --out research/results/pred_test/merged_gliner_dict_final_reranked_v4.csv
