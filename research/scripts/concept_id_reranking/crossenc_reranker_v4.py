#!/usr/bin/env python3
"""
Cross-encoder reranker v4 - Section-aware reranking aligned with KRISSBERT

New in v4:
- SECTION-AWARE FILTERING (aligned with KRISSBERT indexer/linker):
  - NOISY_SECTIONS: Skip mentions in administrative sections (no clinical value)
  - NO_CONTEXT_SECTIONS: Use mention only, no surrounding context for structured sections
- OVERLAP-BASED MATCHING: Handles partial spans via IoU threshold (default 30%)
  - Predicted span "chest" can match gold span "chest pain" if IoU >= 0.3
  - Enables training on imperfect spotter predictions
- Default base model: SapBERT (cambridgeltl/SapBERT-from-PubMedBERT-fulltext)
- Top-k default: 50 (for reranking more candidates)
- GRADIENT ACCUMULATION: Effective larger batch sizes with limited memory
- EARLY STOPPING: Patience-based stopping to prevent overfitting
- RANKING METRICS: MRR and Recall@k in addition to accuracy

Inherited from v3:
- Inverse frequency class weighting to balance rare vs common concepts
- NO_MATCH option: model can abstain if no candidate is appropriate
- Listwise ranking with InfoNCE loss (all candidates + NO_MATCH compete)
- Uses retrieval score as additional signal
- Label smoothing and mention normalization

Output columns:
- concept_id: best concept (empty if no_match=True)
- no_match: True if model thinks no candidate is correct
- no_match_score: probability of NO_MATCH option
- skipped_section: section name if skipped due to noisy section filtering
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


# ─────────────────────────────────────────────────────────────────────────────
# Section definitions (aligned with KRISSBERT indexer/linker)
# ─────────────────────────────────────────────────────────────────────────────

# Clinical note section headers for MIMIC (comprehensive list)
SECTION_HEADERS = [
    "Name:", "Unit No:", "Admission Date:", "Discharge Date:", "Date of Birth:",
    "Sex:", "Service:", "Allergies:", "Attending:", "Chief Complaint:",
    "History of Present Illness:", "Past Medical History:", "Social History:",
    "Family History:", "Physical Exam:", "Pathology:", "Brief Hospital Course:",
    "Medications on Admission:", "Discharge Medications:", "Discharge Disposition:",
    "Discharge Diagnosis:", "Discharge Condition:", "Discharge Instructions:",
    "Followup Instructions:", "Discharge:", "Pertinent Results:", "Studies:",
    "Major Surgical or Invasive Procedure:", "Review of systems:", "REVIEW OF SYSTEMS:",
    "ROS:", "Labs:", "Imaging:", "LABS:", "Vitals:", "Active Issues:",
    "Chronic Issues:", "Transitional Issues:", "FINAL DIAGNOSIS:", "Assessment and Plan:",
    "Impression:",
]

# Sections to skip entirely (administrative data, no clinical value for linking)
NOISY_SECTIONS = {
    "Name:", "Unit No:", "Admission Date:", "Discharge Date:", "Date of Birth:",
    "Sex:", "Service:", "Attending:", "Medications on Admission:",
    "Discharge Medications:", "Followup Instructions:", "Discharge Instructions:",
}

# Sections where context doesn't help (structured lists - use mention only)
NO_CONTEXT_SECTIONS = {
    "Chief Complaint:",
    "Allergies:",
    "Major Surgical or Invasive Procedure:",
}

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
    """Normalize concept ID to string, handling float/int/str formats."""
    if cid is None or (isinstance(cid, float) and np.isnan(cid)):
        return ""
    s = str(cid).strip()
    if 'e' in s.lower() or s.endswith('.0'):
        try:
            s = str(int(float(s)))
        except (ValueError, OverflowError):
            pass
    return s


def normalize_mention(text: Optional[str]) -> str:
    """Normalize mention text for consistent handling."""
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
    """Compute inverse frequency weights for concepts to balance macro IoU."""
    from collections import Counter

    freq = Counter(concept_ids)
    weights = {}
    for cid, count in freq.items():
        weights[cid] = 1.0 / ((count + smooth) ** alpha)

    if weights:
        mean_weight = sum(weights.values()) / len(weights)
        weights = {k: v / mean_weight for k, v in weights.items()}

    return weights


def load_sentence_splitter():
    nlp = spacy.blank("en")
    nlp.add_pipe("sentencizer")
    return nlp


# ─────────────────────────────────────────────────────────────────────────────
# Section-aware context extraction
# ─────────────────────────────────────────────────────────────────────────────

class NoteContextCache:
    """Cache sentence boundaries and section positions per note with section-aware filtering."""

    def __init__(self, nlp, note_text: Dict[str, str]):
        self.nlp = nlp
        self.note_text = note_text
        self._sentence_cache: Dict[str, List[Tuple[int, int, str]]] = {}
        self._section_cache: Dict[str, List[Tuple[int, int, str]]] = {}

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

        # Cache section boundaries with proper start/end positions
        text_lower = text.lower()
        section_starts = []

        for header in SECTION_HEADERS:
            header_lower = header.lower()
            pos = 0
            while True:
                pos = text_lower.find(header_lower, pos)
                if pos == -1:
                    break
                section_starts.append((pos, header))
                pos += 1

        section_starts.sort(key=lambda x: x[0])

        # Convert to (start, end, name) tuples
        sections = []
        for i, (start, name) in enumerate(section_starts):
            end = section_starts[i + 1][0] if i + 1 < len(section_starts) else len(text)
            sections.append((start, end, name))

        self._section_cache[note_id] = sections

    def get_section_for_span(self, note_id: str, start: int, end: int) -> Tuple[str, bool, bool]:
        """
        Get section info for a span.

        Returns:
            (section_name, should_skip, no_context_needed)
        """
        self._ensure_cached(note_id)

        for sec_start, sec_end, sec_name in self._section_cache.get(note_id, []):
            if start >= sec_start and end <= sec_end:
                should_skip = sec_name in NOISY_SECTIONS
                no_context = sec_name in NO_CONTEXT_SECTIONS
                return sec_name.rstrip(":"), should_skip, no_context

        return "unknown", False, False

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

        for sec_start, sec_end, sec_name in self._section_cache.get(note_id, []):
            if sec_start <= offset < sec_end:
                return sec_name.rstrip(":")

        return "unknown"


# ─────────────────────────────────────────────────────────────────────────────
# Concept store
# ─────────────────────────────────────────────────────────────────────────────

class ConceptStore:
    """Load concept info from terms parquet."""

    # Source priority for synonym ordering (lower = higher priority)
    SOURCE_PRIORITY = {
        "train_data": 0,      # Training mentions first (real clinical surface forms)
        "athena_omop": 1,     # OMOP synonyms second (vocabulary coverage)
        "snomed": 2,          # SNOMED synonyms last (already have FSN/pref)
    }

    def __init__(self, parquet_path: str, max_synonyms: int = 20, display_synonyms: int = 10):
        self.display_synonyms = display_synonyms

        df = pd.read_parquet(parquet_path)
        df["concept_id"] = df["concept_id"].astype(str)
        df["term"] = df["term"].astype(str)

        if "desc_type_id" not in df.columns:
            df["desc_type_id"] = ""

        # Add source column if missing (default to snomed)
        if "source" not in df.columns:
            df["source"] = "snomed"

        # FSN (Fully Specified Name)
        fsn_df = df[df["desc_type_id"] == FSN_TYPE].drop_duplicates(subset=["concept_id"])
        self.fsn: Dict[str, str] = dict(zip(fsn_df["concept_id"], fsn_df["term"]))

        # Semantic tags
        self.tags: Dict[str, str] = {}
        if "semantic_tag" in df.columns:
            tag_df = df.dropna(subset=["semantic_tag"]).drop_duplicates(subset=["concept_id"])
            self.tags = dict(zip(tag_df["concept_id"], tag_df["semantic_tag"].astype(str)))

        # Synonyms - sorted by source priority (train_data first, then omop, then snomed)
        syn_df = df[df["desc_type_id"] != FSN_TYPE].drop_duplicates(subset=["concept_id", "term"])

        # Add sort key based on source priority
        syn_df = syn_df.copy()
        syn_df["_sort_key"] = syn_df["source"].map(
            lambda s: self.SOURCE_PRIORITY.get(s, 99)
        )
        syn_df = syn_df.sort_values("_sort_key")

        self.synonyms: Dict[str, List[str]] = {}
        for cid, g in syn_df.groupby("concept_id", sort=False):
            terms = [t.strip() for t in g["term"].tolist() if t.strip()][:max_synonyms]
            self.synonyms[cid] = terms

        # Preferred term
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


# ─────────────────────────────────────────────────────────────────────────────
# Input building
# ─────────────────────────────────────────────────────────────────────────────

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
    """Build input for NO_MATCH option."""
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


# ─────────────────────────────────────────────────────────────────────────────
# Dataset and examples
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class RankingExample:
    """One mention with all its candidates."""
    note_id: str
    mention: str
    context: str
    section: str
    candidates: List[str]
    scores: List[float]
    gold_idx: int  # -1 if not in list
    gold_concept_id: str = ""  # for class weighting


class RankingDataset(Dataset):
    """Dataset for listwise ranking with NO_MATCH option and class weighting."""

    def __init__(
        self,
        examples: List[RankingExample],
        concept_store: ConceptStore,
        tokenizer,
        max_len: int = 256,
        max_candidates: int = 50,
        include_no_match: bool = True,
        concept_weights: Optional[Dict[str, float]] = None,
    ):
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

        max_real = self.max_candidates - 1 if self.include_no_match else self.max_candidates
        candidates = list(ex.candidates[:max_real])
        scores = list(ex.scores[:max_real])

        # Handle gold index with truncation
        if ex.gold_idx >= 0 and ex.gold_idx < len(candidates):
            gold_idx = ex.gold_idx
        elif ex.gold_idx >= 0 and ex.gold_idx < len(ex.candidates):
            gold_cid = ex.candidates[ex.gold_idx]
            gold_score = ex.scores[ex.gold_idx] if ex.gold_idx < len(ex.scores) else 0.0
            if len(candidates) >= max_real:
                candidates[-1] = gold_cid
                scores[-1] = gold_score
                gold_idx = len(candidates) - 1
            else:
                candidates.append(gold_cid)
                scores.append(gold_score)
                gold_idx = len(candidates) - 1
        else:
            gold_idx = len(candidates)  # NO_MATCH index

        # Build input texts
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

        if self.include_no_match:
            texts.append(build_no_match_input(
                mention=ex.mention,
                context=ex.context,
                section=ex.section,
            ))

        num_candidates = len(texts)

        encoded = self.tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        )

        weight = self.concept_weights.get(ex.gold_concept_id, 1.0)

        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "gold_idx": gold_idx,
            "num_candidates": num_candidates,
            "weight": weight,
        }


def collate_fn(batch):
    """Collate function that handles variable number of candidates and class weights."""
    max_cands = max(b["num_candidates"] for b in batch)
    batch_size = len(batch)
    seq_len = batch[0]["input_ids"].shape[1]

    input_ids = torch.zeros(batch_size, max_cands, seq_len, dtype=torch.long)
    attention_mask = torch.zeros(batch_size, max_cands, seq_len, dtype=torch.long)
    gold_idxs = torch.zeros(batch_size, dtype=torch.long)
    mask = torch.zeros(batch_size, max_cands, dtype=torch.bool)
    weights = torch.zeros(batch_size, dtype=torch.float)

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
    """Compute InfoNCE loss over candidates with detailed metrics including MRR."""
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    gold_idxs = batch["gold_idxs"].to(device)
    mask = batch["mask"].to(device)
    weights = batch["weights"].to(device)

    B, C, L = input_ids.shape

    input_ids = input_ids.view(B * C, L)
    attention_mask = attention_mask.view(B * C, L)

    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    logits = logits.view(B, C).squeeze(-1)

    logits = logits.masked_fill(~mask, -1e4)

    if use_weights:
        per_example_loss = F.cross_entropy(
            logits, gold_idxs, label_smoothing=label_smoothing, reduction='none'
        )
        loss = (per_example_loss * weights).mean()
    else:
        loss = F.cross_entropy(logits, gold_idxs, label_smoothing=label_smoothing)

    preds = logits.argmax(dim=1)

    num_valid = mask.sum(dim=1)
    no_match_idx = num_valid - 1

    gold_is_no_match = (gold_idxs == no_match_idx)
    pred_is_no_match = (preds == no_match_idx)
    gold_in_cands_mask = ~gold_is_no_match

    # Compute MRR (Mean Reciprocal Rank) for gold-in-candidates examples
    mrr_sum = 0.0
    recall_at_3_sum = 0
    recall_at_5_sum = 0
    if gold_in_cands_mask.any():
        # Get rankings for each example
        sorted_indices = torch.argsort(logits, dim=1, descending=True)
        for i in range(B):
            if gold_in_cands_mask[i]:
                gold = gold_idxs[i].item()
                rank = (sorted_indices[i] == gold).nonzero(as_tuple=True)[0].item() + 1
                mrr_sum += 1.0 / rank
                if rank <= 3:
                    recall_at_3_sum += 1
                if rank <= 5:
                    recall_at_5_sum += 1

    counts = {
        "n_total": B,
        "n_correct": int((preds == gold_idxs).sum().item()),
        "n_gold_in_cands": int(gold_in_cands_mask.sum().item()),
        "n_gold_in_cands_correct": int((preds[gold_in_cands_mask] == gold_idxs[gold_in_cands_mask]).sum().item()) if gold_in_cands_mask.any() else 0,
        "n_gold_no_match": int(gold_is_no_match.sum().item()),
        "n_gold_no_match_pred_no_match": int(pred_is_no_match[gold_is_no_match].sum().item()) if gold_is_no_match.any() else 0,
        "n_pred_no_match": int(pred_is_no_match.sum().item()),
        "n_pred_no_match_gold_no_match": int(gold_is_no_match[pred_is_no_match].sum().item()) if pred_is_no_match.any() else 0,
        "mrr_sum": mrr_sum,
        "recall_at_3_sum": recall_at_3_sum,
        "recall_at_5_sum": recall_at_5_sum,
    }

    return loss, counts


def compute_overlap(start1: int, end1: int, start2: int, end2: int) -> float:
    """Compute IoU (Intersection over Union) between two spans."""
    inter_start = max(start1, start2)
    inter_end = min(end1, end2)
    if inter_start >= inter_end:
        return 0.0
    intersection = inter_end - inter_start
    union = max(end1, end2) - min(start1, start2)
    return intersection / union if union > 0 else 0.0


def load_examples(
    linked_df: pd.DataFrame,
    gold_df: pd.DataFrame,
    note_context_cache: NoteContextCache,
    topk: int = 50,
    section_filter: bool = True,
    overlap_threshold: float = 0.3,
) -> Tuple[List[RankingExample], Dict[str, int]]:
    """
    Load ranking examples from linked predictions with section-aware filtering.

    Args:
        section_filter: If True, skip noisy sections and use no context for structured sections
        overlap_threshold: Minimum IoU to match predicted span with gold (0.3 = 30% overlap)

    Returns:
        (examples, stats_dict)
    """
    # Build gold lookup by note_id for overlap matching
    gold_df = gold_df.copy()
    gold_df = gold_df.rename(columns={"concept_id": "gold_concept_id"})
    gold_by_note: Dict[str, List[Tuple[int, int, str]]] = {}
    for _, row in gold_df.iterrows():
        note_id = str(row["note_id"])
        if note_id not in gold_by_note:
            gold_by_note[note_id] = []
        gold_by_note[note_id].append((
            safe_int(row["start"]),
            safe_int(row["end"]),
            normalize_concept_id(row["gold_concept_id"]),
        ))

    def find_best_gold_match(note_id: str, pred_start: int, pred_end: int) -> Optional[str]:
        """Find best overlapping gold span and return its concept_id."""
        gold_spans = gold_by_note.get(note_id, [])
        best_iou = 0.0
        best_cid = None
        for g_start, g_end, g_cid in gold_spans:
            iou = compute_overlap(pred_start, pred_end, g_start, g_end)
            if iou > best_iou:
                best_iou = iou
                best_cid = g_cid
        return best_cid if best_iou >= overlap_threshold else None

    examples = []
    stats = {
        "total": 0,
        "exact_match": 0,
        "overlap_match": 0,
        "no_gold_match": 0,
        "skipped_noisy": 0,
        "no_context": 0,
        "with_context": 0,
        "no_candidates": 0,
    }

    # Iterate over ALL linked predictions (not just exact matches)
    for _, row in tqdm(linked_df.iterrows(), total=len(linked_df), desc="Loading examples"):
        stats["total"] += 1

        note_id = str(row["note_id"])
        start = safe_int(row["start"])
        end = safe_int(row["end"])

        raw_candidates = split_pipe(row.get("concept_candidates", ""))[:topk]
        candidates = [normalize_concept_id(c) for c in raw_candidates]
        scores_str = split_pipe(row.get("candidate_scores", ""))[:topk]
        scores = [float(s) if s else 0.0 for s in scores_str]

        while len(scores) < len(candidates):
            scores.append(0.0)

        if not candidates:
            stats["no_candidates"] += 1
            continue

        # Find gold concept via overlap matching
        gold_cid = find_best_gold_match(note_id, start, end)
        if gold_cid is None:
            stats["no_gold_match"] += 1
            continue  # Skip if no overlapping gold span found

        # Check if it was exact or overlap match
        gold_spans = gold_by_note.get(note_id, [])
        is_exact = any(g_start == start and g_end == end for g_start, g_end, _ in gold_spans)
        if is_exact:
            stats["exact_match"] += 1
        else:
            stats["overlap_match"] += 1

        gold_idx = candidates.index(gold_cid) if gold_cid in candidates else -1

        # Get section info for filtering
        section_name, should_skip, no_context = note_context_cache.get_section_for_span(
            note_id, start, end
        )

        # Skip noisy sections if filtering enabled
        if section_filter and should_skip:
            stats["skipped_noisy"] += 1
            continue

        # Get context (or empty for no-context sections)
        mention_raw = clamp_str(row.get("mention_raw") or row.get("mention", ""), 128)
        mention = normalize_mention(mention_raw)

        if section_filter and no_context:
            # Use mention only, no surrounding context
            context = mention
            stats["no_context"] += 1
        else:
            context = note_context_cache.get_sentence_context(note_id, start, end)
            stats["with_context"] += 1

        examples.append(RankingExample(
            note_id=note_id,
            mention=mention,
            context=context,
            section=section_name,
            candidates=candidates,
            scores=scores,
            gold_idx=gold_idx,
            gold_concept_id=gold_cid,
        ))

    return examples, stats


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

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

    # Create cached context parser
    nlp = load_sentence_splitter()
    note_context_cache = NoteContextCache(nlp, note_text)
    examples, stats = load_examples(
        linked, gold, note_context_cache,
        topk=args.topk,
        section_filter=args.section_filter,
        overlap_threshold=args.overlap_threshold,
    )

    # Report statistics
    print(f"\nSection filtering: {'ENABLED' if args.section_filter else 'disabled'}")
    print(f"Overlap threshold: {args.overlap_threshold:.0%} IoU")
    print(f"Total linked predictions: {stats['total']:,}")
    print(f"  - Exact span match: {stats['exact_match']:,}")
    print(f"  - Overlap match (partial spans): {stats['overlap_match']:,}")
    print(f"  - No gold match: {stats['no_gold_match']:,}")
    if args.section_filter:
        print(f"  - Skipped (noisy sections): {stats['skipped_noisy']:,}")
        print(f"  - No context (structured): {stats['no_context']:,}")
        print(f"  - With context: {stats['with_context']:,}")
    print(f"  - No candidates: {stats['no_candidates']:,}")

    gold_in_cands = sum(1 for e in examples if e.gold_idx >= 0)
    no_match_cases = len(examples) - gold_in_cands
    print(f"\nFinal examples: {len(examples):,}")
    print(f"  - Gold in candidates: {gold_in_cands:,} ({gold_in_cands/len(examples):.1%})")
    print(f"  - NO_MATCH cases: {no_match_cases:,} ({no_match_cases/len(examples):.1%})")

    # Split by note_id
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

    # Compute class weights
    use_class_weights = args.class_weight_alpha > 0
    concept_weights = None
    if use_class_weights:
        train_concept_ids = [e.gold_concept_id for e in train_examples]
        concept_weights = compute_class_weights(
            train_concept_ids,
            alpha=args.class_weight_alpha,
            smooth=1.0,
        )
        weight_values = list(concept_weights.values())
        print(f"\nClass weighting: alpha={args.class_weight_alpha}")
        print(f"  Weight range: [{min(weight_values):.3f}, {max(weight_values):.3f}]")
        print(f"  Weight mean: {np.mean(weight_values):.3f}")
        print(f"  Unique concepts: {len(concept_weights):,}")

    # Load model and tokenizer
    print(f"\nBase model: {args.model}")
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

    # Mixed precision
    use_fp16 = args.fp16 and torch.cuda.is_available()
    scaler = GradScaler("cuda") if use_fp16 else None
    if use_fp16:
        print("Using mixed precision training (fp16)")

    if args.label_smoothing > 0:
        print(f"Using label smoothing: {args.label_smoothing}")

    best_val_acc = 0.0
    best_path = os.path.join(args.out_dir, "best")

    def compute_metrics_from_counts(counts: Dict[str, int]) -> Dict[str, float]:
        n = counts["n_total"]
        n_gold_in = counts["n_gold_in_cands"]
        return {
            "acc": counts["n_correct"] / n if n > 0 else 0.0,
            "acc_gold_in_cands": (
                counts["n_gold_in_cands_correct"] / n_gold_in
                if n_gold_in > 0 else 0.0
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
            "mrr": counts["mrr_sum"] / n_gold_in if n_gold_in > 0 else 0.0,
            "recall_at_3": counts["recall_at_3_sum"] / n_gold_in if n_gold_in > 0 else 0.0,
            "recall_at_5": counts["recall_at_5_sum"] / n_gold_in if n_gold_in > 0 else 0.0,
        }

    # Early stopping
    patience = args.patience
    patience_counter = 0

    # Gradient accumulation
    grad_accum_steps = args.grad_accum_steps
    effective_batch_size = args.batch * grad_accum_steps
    print(f"\nGradient accumulation: {grad_accum_steps} steps (effective batch={effective_batch_size})")
    print(f"Early stopping patience: {patience} epochs")

    def init_counts():
        return {
            "n_total": 0, "n_correct": 0, "n_gold_in_cands": 0, "n_gold_in_cands_correct": 0,
            "n_gold_no_match": 0, "n_gold_no_match_pred_no_match": 0, "n_pred_no_match": 0,
            "n_pred_no_match_gold_no_match": 0, "mrr_sum": 0.0, "recall_at_3_sum": 0, "recall_at_5_sum": 0,
        }

    for epoch in range(1, args.epochs + 1):
        # Train
        model.train()
        train_loss_sum = 0.0
        train_counts = init_counts()

        optimizer.zero_grad()
        for step, batch in enumerate(tqdm(train_loader, desc=f"Epoch {epoch} train")):
            if use_fp16:
                with autocast("cuda"):
                    loss, counts = compute_loss(
                        model, batch, device, args.label_smoothing,
                        use_weights=use_class_weights
                    )
                    loss = loss / grad_accum_steps  # Scale for accumulation
                scaler.scale(loss).backward()

                if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(train_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
                    scheduler.step()
            else:
                loss, counts = compute_loss(
                    model, batch, device, args.label_smoothing,
                    use_weights=use_class_weights
                )
                loss = loss / grad_accum_steps  # Scale for accumulation
                loss.backward()

                if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(train_loader):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad()
                    scheduler.step()

            train_loss_sum += loss.item() * grad_accum_steps * counts["n_total"]
            for k in train_counts:
                train_counts[k] += counts[k]

        train_loss = train_loss_sum / train_counts["n_total"] if train_counts["n_total"] > 0 else 0.0
        train_metrics = compute_metrics_from_counts(train_counts)

        # Validate
        model.eval()
        val_loss_sum = 0.0
        val_counts = init_counts()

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
              f"acc_gold={train_metrics['acc_gold_in_cands']:.4f} MRR={train_metrics['mrr']:.4f}")
        print(f"  Val:   loss={val_loss:.4f} acc={val_metrics['acc']:.4f} "
              f"acc_gold={val_metrics['acc_gold_in_cands']:.4f} MRR={val_metrics['mrr']:.4f}")
        print(f"         R@3={val_metrics['recall_at_3']:.4f} R@5={val_metrics['recall_at_5']:.4f} "
              f"abstain={val_metrics['abstention_rate']:.2%}")
        print(f"         NO_MATCH: prec={val_metrics['no_match_precision']:.4f} rec={val_metrics['no_match_recall']:.4f}")

        if val_metrics["acc_gold_in_cands"] > best_val_acc:
            best_val_acc = val_metrics["acc_gold_in_cands"]
            patience_counter = 0
            model.save_pretrained(best_path)
            tokenizer.save_pretrained(best_path)
            print(f"  Saved best model (val_acc_gold={best_val_acc:.4f})")
        else:
            patience_counter += 1
            print(f"  No improvement ({patience_counter}/{patience})")
            if patience_counter >= patience:
                print(f"\nEarly stopping triggered after {epoch} epochs")
                break

    print(f"\nTraining done. Best val_acc_gold_in_cands: {best_val_acc:.4f}")
    print(f"Best model saved to: {best_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Prediction
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def predict(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Load data
    linked = pd.read_csv(args.linked, dtype={"note_id": str, "concept_candidates": str, "concept_id": str})
    notes = pd.read_csv(args.notes, dtype={"note_id": str, "text": str})
    note_text = dict(zip(notes["note_id"], notes["text"]))

    nlp = load_sentence_splitter()
    note_context_cache = NoteContextCache(nlp, note_text)
    concept_store = ConceptStore(args.terms, max_synonyms=20)

    # Load model
    tokenizer = AutoTokenizer.from_pretrained(args.ckpt)
    model = AutoModelForSequenceClassification.from_pretrained(args.ckpt).to(device)
    model.eval()

    print(f"Section filtering: {'ENABLED' if args.section_filter else 'disabled'}")

    # Phase 1: Preprocess
    print("Phase 1: Building input texts...")
    preprocessed = []
    empty_rows = []
    skipped_rows = []
    stats = {"total": 0, "skipped_noisy": 0, "no_context": 0, "with_context": 0, "empty_candidates": 0}

    for _, row in tqdm(linked.iterrows(), total=len(linked), desc="Preprocessing"):
        stats["total"] += 1
        note_id = str(row["note_id"])
        start = safe_int(row["start"])
        end = safe_int(row["end"])

        raw_candidates = split_pipe(row.get("concept_candidates", ""))[:args.topk]
        candidates = [normalize_concept_id(c) for c in raw_candidates]
        scores_str = split_pipe(row.get("candidate_scores", ""))[:args.topk]
        scores = [float(s) if s else 0.0 for s in scores_str]

        while len(scores) < len(candidates):
            scores.append(0.0)

        mention_raw = clamp_str(row.get("mention_raw") or row.get("mention", ""), 128)
        mention = normalize_mention(mention_raw)

        # Get section info
        section_name, should_skip, no_context = note_context_cache.get_section_for_span(
            note_id, start, end
        )

        # Skip noisy sections if filtering enabled
        if args.section_filter and should_skip:
            stats["skipped_noisy"] += 1
            skipped_rows.append({
                "note_id": note_id,
                "start": start,
                "end": end,
                "mention": mention,
                "concept_id": "",
                "concept_score": None,
                "no_match": True,
                "no_match_score": 1.0,
                "concept_candidates": "|".join(candidates),
                "candidate_scores": "|".join(f"{s:.4f}" for s in scores),
                "skipped_section": section_name,
            })
            continue

        if not candidates:
            stats["empty_candidates"] += 1
            empty_rows.append({
                "note_id": note_id,
                "start": start,
                "end": end,
                "mention": mention,
                "concept_id": "",
                "concept_score": None,
                "no_match": True,
                "no_match_score": 1.0,
                "concept_candidates": "",
                "candidate_scores": "",
                "skipped_section": "",
            })
            continue

        # Get context
        if args.section_filter and no_context:
            context = mention
            stats["no_context"] += 1
        else:
            context = note_context_cache.get_sentence_context(note_id, start, end)
            stats["with_context"] += 1

        # Build inputs
        texts = []
        for cid, score in zip(candidates, scores):
            texts.append(build_input(
                mention=mention,
                context=context,
                section=section_name,
                candidate_text=concept_store.get_text(cid),
                retrieval_score=score,
            ))

        no_match_idx = len(texts)
        texts.append(build_no_match_input(mention, context, section_name))

        preprocessed.append({
            "note_id": note_id,
            "start": start,
            "end": end,
            "mention": mention,
            "candidates": candidates,
            "texts": texts,
            "no_match_idx": no_match_idx,
        })

    print(f"\nPreprocessing stats:")
    print(f"  Total: {stats['total']:,}")
    print(f"  Skipped (noisy): {stats['skipped_noisy']:,}")
    print(f"  Empty candidates: {stats['empty_candidates']:,}")
    print(f"  No context: {stats['no_context']:,}")
    print(f"  With context: {stats['with_context']:,}")

    # Phase 2: Batched inference
    print(f"\nPhase 2: Batched inference on {len(preprocessed):,} rows...")
    inference_batch_size = args.inference_batch

    out_rows = list(empty_rows) + list(skipped_rows)

    for batch_start in tqdm(range(0, len(preprocessed), inference_batch_size), desc="Inference"):
        batch_items = preprocessed[batch_start:batch_start + inference_batch_size]

        all_texts = []
        boundaries = []
        for item in batch_items:
            start_idx = len(all_texts)
            all_texts.extend(item["texts"])
            end_idx = len(all_texts)
            boundaries.append((start_idx, end_idx, item["no_match_idx"]))

        encoded = tokenizer(
            all_texts,
            padding=True,
            truncation=True,
            max_length=args.max_len,
            return_tensors="pt",
        ).to(device)

        all_logits = model(**encoded).logits.squeeze(-1).cpu()

        for item, (start_idx, end_idx, no_match_idx) in zip(batch_items, boundaries):
            logits = all_logits[start_idx:end_idx]
            probs = F.softmax(logits, dim=0).numpy()

            no_match_prob = float(probs[no_match_idx])
            best_idx = int(np.argmax(probs))
            is_no_match = (best_idx == no_match_idx) and (no_match_prob > args.no_match_threshold)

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
                "skipped_section": "",
            })

    out_df = pd.DataFrame(out_rows)
    out_df.to_csv(args.out, index=False)
    print(f"\nWrote: {args.out} ({len(out_df):,} rows)")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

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
    train_parser.add_argument("--model", default="cambridgeltl/SapBERT-from-PubMedBERT-fulltext",
                              help="Base model (default: SapBERT)")
    train_parser.add_argument("--topk", type=int, default=50)
    train_parser.add_argument("--max_len", type=int, default=256)
    train_parser.add_argument("--batch", type=int, default=2)
    train_parser.add_argument("--lr", type=float, default=2e-5)
    train_parser.add_argument("--epochs", type=int, default=5)
    train_parser.add_argument("--val_split", type=float, default=0.1)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--fp16", action="store_true", help="Use mixed precision training")
    train_parser.add_argument("--label_smoothing", type=float, default=0.1)
    train_parser.add_argument("--class_weight_alpha", type=float, default=0.5,
                              help="Class weighting alpha (0=uniform, 0.5=sqrt inverse, 1=full inverse)")
    train_parser.add_argument("--grad_accum_steps", type=int, default=4,
                              help="Gradient accumulation steps (effective batch = batch * grad_accum_steps)")
    train_parser.add_argument("--patience", type=int, default=3,
                              help="Early stopping patience (number of epochs without improvement)")
    train_parser.add_argument("--section_filter", action="store_true", default=True,
                              help="Enable section-aware filtering (default: enabled)")
    train_parser.add_argument("--no_section_filter", action="store_false", dest="section_filter",
                              help="Disable section filtering")
    train_parser.add_argument("--overlap_threshold", type=float, default=0.3,
                              help="Min IoU to match predicted span with gold (default: 0.3 = 30%%)")

    # Predict
    pred_parser = subparsers.add_parser("predict")
    pred_parser.add_argument("--linked", required=True, help="Linked predictions CSV")
    pred_parser.add_argument("--notes", required=True, help="Notes CSV")
    pred_parser.add_argument("--terms", required=True, help="Terms parquet")
    pred_parser.add_argument("--ckpt", required=True, help="Model checkpoint")
    pred_parser.add_argument("--out", required=True, help="Output CSV")
    pred_parser.add_argument("--topk", type=int, default=50)
    pred_parser.add_argument("--max_len", type=int, default=256)
    pred_parser.add_argument("--inference_batch", type=int, default=32)
    pred_parser.add_argument("--no_match_threshold", type=float, default=0.5)
    pred_parser.add_argument("--section_filter", action="store_true", default=True,
                              help="Enable section-aware filtering (default: enabled)")
    pred_parser.add_argument("--no_section_filter", action="store_false", dest="section_filter",
                              help="Disable section filtering")

    args = parser.parse_args()

    if args.cmd == "train":
        train(args)
    else:
        predict(args)


if __name__ == "__main__":
    main()


# Training example (SapBERT with section filtering):
# python research/scripts/concept_id_reranking/crossenc_reranker_v4.py train \
#   --linked research/results/pred_test/merged_train_v2_dict_cleaned_linked_krissbert_w20_k100.csv \
#   --gold research/data/train_annotations_cleaned.csv \
#   --notes research/data/mimic-iv_notes_training_set.csv \
#   --terms research/data/snomedgraph/terms.parquet \
#   --out_dir research/models/reranker_v4_sapbert \
#   --topk 50 \
#   --batch 2 \
#   --epochs 5 \
#   --fp16

# Prediction example:
# python research/scripts/concept_id_reranking/crossenc_reranker_v4.py predict \
#   --linked research/results/pred_test/merged_gliner_dict_final_linked_krissbert_w20.csv \
#   --notes research/data/mimic-iv_notes_test_set.csv \
#   --terms research/data/snomedgraph/terms.parquet \
#   --ckpt research/models/reranker_v4_sapbert/best \
#   --out research/results/pred_test/merged_gliner_dict_final_reranked_v4.csv

# source snomedenv/bin/activate && python research/scripts/concept_id_reranking/crossenc_reranker_v4.py predict \
#   --linked scratch/winners/error_analysis_stage1/span_refinement/merged_dict_finalmodel_test_bl35_p05_medsfilter_linked_krissbert_v2.csv \
#   --notes research/data/mimic-iv_notes_test_set.csv \
#   --terms research/data/snomedgraph/terms_with_mention_omop_indexed_output.parquet \
#   --ckpt research/models/reranker_v4_sapbert/best \
#   --out scratch/winners/error_analysis_stage1/span_refinement/merged_dict_finalmodel_test_bl35_p05_medsfilter_reranked_v4.csv \
#   --topk 50 \
#   --inference_batch 32

