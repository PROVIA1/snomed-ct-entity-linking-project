#!/usr/bin/env python3
"""
LLM-based Concept Reranker for SNOMED CT Entity Linking

Uses a large language model to select the best SNOMED CT concept from a list of
candidates retrieved by vector search. The model considers:
- Surrounding context words to disambiguate term meaning
- Clinical note section (e.g., "discharge diagnosis", "physical exam")
- Concept descriptions with category tags and synonyms

Inputs:
    --linked: CSV with columns [note_id, start, end, mention, concept_candidates]
              concept_candidates is pipe-separated list of candidate concept IDs
    --notes:  CSV with columns [note_id, text] for context extraction
    --terms:  Parquet with columns [concept_id, term, desc_type_id, semantic_tag]
    --gold:   (evaluate only) CSV with columns [note_id, start, end, concept_id]

Outputs:
    CSV with reranked predictions including concept_id, confidence, section, context
"""

from __future__ import annotations

import argparse
import math
import re
from typing import Dict, List, Optional, Tuple

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


# MIMIC discharge notes are organized into sections (e.g., "History of Present
# Illness", "Discharge Medications"). Detecting which section a term appears in
# helps disambiguate its meaning - the same term may refer to different concepts
# depending on whether it appears in medications vs. diagnosis sections.

SECTION_HEADERS = [
    "chief complaint:",
    "history of present illness:",
    "past medical history:",
    "medications on admission:",
    "allergies:",
    "social history:",
    "family history:",
    "physical exam:",
    "pertinent results:",
    "brief hospital course:",
    "discharge medications:",
    "discharge disposition:",
    "discharge diagnosis:",
    "discharge condition:",
    "discharge instructions:",
    "followup instructions:",
    "admission date:",
    "attending:",
    "major surgical or invasive procedure:",
    "impression:",
    "facility:",
]


def build_section_regex():
    """Build regex to detect section headers."""
    patterns = []
    for h in SECTION_HEADERS:
        tokens = h.strip().split()
        if tokens:
            pat = r"\s+".join(re.escape(t) for t in tokens)
            patterns.append(pat)
    if not patterns:
        return re.compile(r"(?!x)x")
    return re.compile(r"(?im)^[ \t]*(" + "|".join(patterns) + r")")


SECTION_RE = build_section_regex()


def extract_section_spans(text: str) -> List[Tuple[int, int, str]]:
    """Extract section header positions and names from text."""
    if not text:
        return []
    spans = []
    for m in SECTION_RE.finditer(text):
        header = m.group(1).strip().lower()
        spans.append((m.start(), m.end(), header))
    spans.sort(key=lambda x: x[0])
    return spans


def get_section_for_offset(section_spans: List[Tuple[int, int, str]], offset: int) -> str:
    """Get the section name for a given character offset."""
    if not section_spans:
        return "unknown"

    section = "unknown"
    for start, end, name in section_spans:
        if start <= offset:
            section = name
        else:
            break
    return section


# Sentence boundary pattern - handles common abbreviations to avoid false splits
SENTENCE_END_RE = re.compile(
    r'(?<=[.!?])\s+(?=[A-Z])|'  # Period/!/? followed by space and capital
    r'(?<=\n)\s*(?=\S)',        # Newline boundaries
    re.MULTILINE
)


def _check_nltk_available() -> bool:
    """Check if NLTK and required tokenizer data are actually available."""
    try:
        import nltk
        from nltk.tokenize import sent_tokenize
        # Test that tokenizer data is present by running it
        sent_tokenize("Test sentence. Another one.")
        return True
    except Exception:
        return False


def _try_download_nltk_data() -> bool:
    """Attempt to download NLTK sentence tokenizer data."""
    try:
        import nltk
        # Try both resource names for compatibility across NLTK versions
        for resource in ['punkt_tab', 'punkt']:
            try:
                nltk.download(resource, quiet=True)
                from nltk.tokenize import sent_tokenize
                sent_tokenize("Test.")
                return True
            except Exception:
                continue
        return False
    except Exception:
        return False


# Initialize NLTK availability
HAS_NLTK = _check_nltk_available()
if not HAS_NLTK:
    HAS_NLTK = _try_download_nltk_data()


def _split_sentences_with_spans(text: str) -> List[Tuple[int, int, str]]:
    """
    Split text into sentences while tracking character offsets.
    Returns list of (start, end, sentence_text) tuples.
    """
    if HAS_NLTK:
        try:
            from nltk.tokenize import sent_tokenize
            sentences = sent_tokenize(text)

            # Build spans by searching sequentially (more robust than text.find)
            spans = []
            search_start = 0
            for sent in sentences:
                # Find this sentence starting from where we left off
                idx = text.find(sent, search_start)
                if idx == -1:
                    # Fallback: try to find with normalized whitespace
                    # This handles cases where tokenizer changed whitespace
                    idx = search_start
                spans.append((idx, idx + len(sent), sent))
                search_start = idx + len(sent)
            return spans
        except Exception:
            pass

    # Fallback: use regex-based splitting that preserves offsets
    spans = []
    last_end = 0
    for match in SENTENCE_END_RE.finditer(text):
        sent_end = match.start()
        if sent_end > last_end:
            sent = text[last_end:sent_end].strip()
            if sent:
                # Find actual start (skip leading whitespace)
                actual_start = last_end
                while actual_start < sent_end and text[actual_start].isspace():
                    actual_start += 1
                spans.append((actual_start, sent_end, text[actual_start:sent_end]))
        last_end = match.end()

    # Don't forget the last segment
    if last_end < len(text):
        sent = text[last_end:].strip()
        if sent:
            actual_start = last_end
            while actual_start < len(text) and text[actual_start].isspace():
                actual_start += 1
            spans.append((actual_start, len(text), text[actual_start:]))

    # If no splits found, return whole text as one sentence
    if not spans:
        stripped = text.strip()
        if stripped:
            start = text.find(stripped[0])
            spans.append((start, start + len(stripped), stripped))

    return spans


def extract_context(
    text: str,
    start: int,
    end: int,
    num_sentences_before: int = 1,
    num_sentences_after: int = 1,
) -> str:
    """
    Extract full sentences around a mention for context.

    Returns the sentence(s) containing the mention, plus surrounding sentences.
    The mention is marked with brackets: [mention]
    """
    if not text:
        return ""

    sentence_spans = _split_sentences_with_spans(text)
    if not sentence_spans:
        mention = text[start:end]
        return f"[{mention}]"

    # Find which sentence contains the mention
    mention_sentence_idx = 0
    for i, (sent_start, sent_end, _) in enumerate(sentence_spans):
        if sent_start <= start < sent_end:
            mention_sentence_idx = i
            break
        elif start < sent_start:
            # Mention is before this sentence (in a gap), use previous
            mention_sentence_idx = max(0, i - 1)
            break
    else:
        # Mention is after all sentences
        mention_sentence_idx = len(sentence_spans) - 1

    # Get range of sentences to include
    start_idx = max(0, mention_sentence_idx - num_sentences_before)
    end_idx = min(len(sentence_spans), mention_sentence_idx + num_sentences_after + 1)

    # Build context with mention marked
    context_parts = []
    for i in range(start_idx, end_idx):
        sent_start, sent_end, sent = sentence_spans[i]

        if i == mention_sentence_idx and sent_start <= start < sent_end:
            # Mark the mention within this sentence
            mention_rel_start = max(0, start - sent_start)
            mention_rel_end = min(len(sent), end - sent_start)

            # Validate offsets before slicing
            if 0 <= mention_rel_start <= mention_rel_end <= len(sent):
                marked_sent = (
                    sent[:mention_rel_start] +
                    "[" + sent[mention_rel_start:mention_rel_end] + "]" +
                    sent[mention_rel_end:]
                )
                context_parts.append(marked_sent)
            else:
                # Offset mismatch - try string search fallback
                mention_text = text[start:end] if 0 <= start < end <= len(text) else ""
                if mention_text and mention_text in sent:
                    # Found mention via string search
                    idx = sent.find(mention_text)
                    marked_sent = sent[:idx] + "[" + mention_text + "]" + sent[idx + len(mention_text):]
                    context_parts.append(marked_sent)
                else:
                    context_parts.append(sent)
        else:
            context_parts.append(sent)

    return " ".join(context_parts)


def safe_int(x, default=0) -> int:
    """Convert to int, returning default if conversion fails."""
    try:
        return int(x)
    except Exception:
        return default


def split_pipe(s: Optional[str]) -> List[str]:
    """Split pipe-separated string into list. Handles NaN and None."""
    if s is None or (isinstance(s, float) and math.isnan(s)):
        return []
    s = str(s)
    return s.split("|") if s else []


def clamp_str(s: Optional[str], max_len: int = 2000) -> str:
    """Truncate string to max length. Handles NaN and None."""
    if s is None or (isinstance(s, float) and math.isnan(s)):
        return ""
    s = str(s)
    return s[:max_len] if len(s) > max_len else s


# SNOMED CT concepts have detailed semantic tags (e.g., "disorder", "finding",
# "morphologic abnormality"). We collapse these into 3 high-level categories
# to simplify the classification task for the LLM.

TAG_TO_CATEGORY = {
    "finding": "clinical finding",
    "disorder": "clinical finding",
    "body structure": "body structure",
    "morphologic abnormality": "body structure",
    "cell structure": "body structure",
    "procedure": "procedure",
    "regime/therapy": "procedure",
}


class ConceptStore:
    """
    Loads SNOMED CT concept metadata from parquet and provides formatted
    descriptions for each concept including primary term, category, and synonyms.

    Output format: "Primary term [category: original_tag] (also: syn1, syn2, syn3)"
    """

    # SNOMED CT description type ID for Fully Specified Name (FSN)
    # FSN is the unambiguous primary term, other desc_type_ids are synonyms
    FSN_TYPE = "900000000000003001"

    def __init__(self, parquet_path: str, max_synonyms: int = 3):
        self.max_synonyms = max_synonyms

        df = pd.read_parquet(parquet_path)
        df["concept_id"] = df["concept_id"].astype(str)
        df["term"] = df["term"].astype(str)
        if "desc_type_id" in df.columns:
            df["desc_type_id"] = df["desc_type_id"].astype(str)

        # Get category from semantic_tag column (store both original and collapsed)
        self.category: Dict[str, str] = {}
        self.original_tag: Dict[str, str] = {}
        if "semantic_tag" in df.columns:
            for cid, g in df.groupby("concept_id"):
                tag = g["semantic_tag"].dropna().iloc[0] if not g["semantic_tag"].dropna().empty else None
                if tag:
                    tag_lower = str(tag).lower()
                    self.original_tag[str(cid)] = tag_lower
                    self.category[str(cid)] = TAG_TO_CATEGORY.get(tag_lower, tag_lower)

        # Get FSN (primary term) for each concept
        self.primary: Dict[str, str] = {}
        if "desc_type_id" in df.columns:
            fsn_df = df[df["desc_type_id"] == self.FSN_TYPE].drop_duplicates(subset=["concept_id"])
            for _, row in fsn_df.iterrows():
                cid = str(row["concept_id"])
                # Strip the semantic tag in parentheses from FSN
                clean = re.sub(r"\s*\([^)]+\)$", "", str(row["term"]).strip()).strip()
                self.primary[cid] = clean
        else:
            # Fallback: use first term as primary
            for cid, g in df.groupby("concept_id"):
                term = g["term"].iloc[0]
                clean = re.sub(r"\s*\([^)]+\)$", "", str(term).strip()).strip()
                self.primary[str(cid)] = clean

        # Get synonyms (all non-FSN terms)
        self.synonyms: Dict[str, List[str]] = {}
        if "desc_type_id" in df.columns:
            syn_df = df[df["desc_type_id"] != self.FSN_TYPE].drop_duplicates(subset=["concept_id", "term"])
            for cid, g in syn_df.groupby("concept_id"):
                cid = str(cid)
                primary_lower = self.primary.get(cid, "").lower()
                seen = {primary_lower} if primary_lower else set()
                terms = []
                for t in g["term"].tolist():
                    clean = str(t).strip()
                    if clean and clean.lower() not in seen:
                        terms.append(clean)
                        seen.add(clean.lower())
                        if len(terms) >= max_synonyms:
                            break
                self.synonyms[cid] = terms
        else:
            # Fallback: use remaining terms as synonyms
            for cid, g in df.groupby("concept_id"):
                cid = str(cid)
                primary_lower = self.primary.get(cid, "").lower()
                seen = {primary_lower} if primary_lower else set()
                terms = []
                for t in g["term"].tolist()[1:]:
                    clean = re.sub(r"\s*\([^)]+\)$", "", str(t).strip()).strip()
                    if clean and clean.lower() not in seen:
                        terms.append(clean)
                        seen.add(clean.lower())
                        if len(terms) >= max_synonyms:
                            break
                self.synonyms[cid] = terms

    def get_text(self, concept_id: str, include_id: bool = True) -> str:
        """
        Get formatted concept description.

        Format: 'Primary [category: original_tag] (also: syn1, syn2)'
        When collapsed category differs from original tag, both are shown.
        """
        cid = str(concept_id)
        primary = self.primary.get(cid)

        if not primary:
            return f"Concept {cid}" if include_id else "Unknown"

        cat = self.category.get(cid)
        orig_tag = self.original_tag.get(cid)
        syns = self.synonyms.get(cid, [])

        result = primary
        if cat:
            # Show both collapsed category and original tag when they differ
            if orig_tag and orig_tag != cat:
                result = f"{primary} [{cat}: {orig_tag}]"
            else:
                result = f"{primary} [{cat}]"
        if syns:
            result = f"{result} (also: {', '.join(syns)})"

        return f"{cid} - {result}" if include_id else result


SYSTEM_PROMPT = """You are an expert medical terminologist specializing in SNOMED CT coding. Your task is to map clinical terms from hospital discharge notes to the correct SNOMED CT concept.

You have deep knowledge of:
- Clinical findings (diseases, disorders, signs, symptoms)
- Body structures (anatomy, morphologic abnormalities)
- Procedures (surgeries, diagnostic tests, treatments)

You understand that the same term can have different meanings depending on clinical context. You carefully consider the surrounding text and note section to determine the intended meaning."""


class LLMReranker:
    """
    Uses a large language model to select the best SNOMED CT concept from candidates.

    The model receives context, section name, and numbered candidate list, then
    scores each valid answer by computing log P(answer_tokens | prompt).

    Uses proper sequence-level scoring: for each candidate answer, we compute
    the sum of log probabilities for all tokens in that answer. This handles
    multi-token answers (like "-1") and space-prefixed tokens correctly.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-32B-Instruct",
        load_in_4bit: bool = True,
        device_map: str = "auto",
    ):
        print(f"Loading model: {model_name}")

        if load_in_4bit:
            # 4-bit quantization reduces VRAM usage (~4x) with minimal quality loss
            # nf4 (normalized float 4) is optimized for normally distributed weights
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                quantization_config=bnb_config,
                device_map=device_map,
                trust_remote_code=True,
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16,
                device_map=device_map,
                trust_remote_code=True,
            )

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
        )
        self.model.eval()

        # Precompute answer tokenizations for speed (avoids repeated encode calls)
        self._answer_cache: Dict[str, Optional[torch.Tensor]] = {}
        print("Model loaded successfully")

    def _get_answer_ids(self, ans_text: str) -> Optional[torch.Tensor]:
        """Get cached tokenization for answer text."""
        if ans_text not in self._answer_cache:
            ids = self.tokenizer.encode(ans_text, add_special_tokens=False, return_tensors="pt")
            if ids.numel() == 0:
                self._answer_cache[ans_text] = None
            else:
                self._answer_cache[ans_text] = ids.to(self.model.device)
        return self._answer_cache[ans_text]

    def build_prompt(
        self,
        mention: str,
        candidates: List[Tuple[str, str]],
        context: str,
        section: str,
    ) -> str:
        """
        Build the LLM prompt for concept selection.

        Args:
            mention: The medical term to classify
            candidates: List of (concept_id, description) tuples
            context: Surrounding words from the clinical note
            section: Section name where the term appears

        Returns:
            Formatted prompt string for the LLM
        """
        candidate_lines = []
        for i, (cid, text) in enumerate(candidates):
            candidate_lines.append(f"{i}: {cid} - {text}")
        candidate_list = "\n".join(candidate_lines)

        prompt = f"""You are presented with a specific medical term that requires classification. Below is a list of the top-{len(candidates)} most similar SNOMED CT codes, obtained through a vector search.

Each code is formatted as: "index: concept_id - Primary term [category: specific_type] (also: synonym1, synonym2)". The index (0, 1, 2, ...) is what you should reply with. The synonyms in parentheses are alternative names for the same concept.

The category tag in brackets indicates its SNOMED CT hierarchy. When shown as [category: specific_type], the specific_type gives more detail:
- [clinical finding] includes observable clinical states: diseases, disorders, diagnoses, signs, symptoms, and complications. These represent what is observed or diagnosed in a patient (e.g., "chest pain", "pneumonia", "fever", "fracture of femur")
  - [clinical finding: disorder] - diseases and pathological conditions
  - [clinical finding: finding] - signs, symptoms, and clinical observations
- [body structure] includes anatomical locations and structural abnormalities: organs, tissues, body regions, and morphologic changes like masses, lesions, or deformities. These represent WHERE something occurs or WHAT structure is affected (e.g., "lung structure", "left ventricle", "inflammatory mass")
  - [body structure: morphologic abnormality] - structural/pathological changes
  - [body structure: cell structure] - cellular level structures
- [procedure] includes healthcare activities performed on a patient: surgical operations, diagnostic tests, imaging studies, therapeutic interventions, and treatments. These represent actions DONE TO the patient (e.g., "appendectomy", "chest X-ray", "blood transfusion", "physical therapy")
  - [procedure: regime/therapy] - treatment protocols and therapeutic regimens

Term to Annotate: {mention}
Section name: {section}
Context of the term: {context}

Classification Codes:
{candidate_list}

Instructions:
- Use the context to understand the meaning of the term as it appears in the clinical note. The same word can refer to different concepts depending on surrounding text.
- The section name indicates which section of the clinical note the term was extracted from. Use this for additional disambiguation.
- Review the classification codes and their descriptions carefully.
- Ensure the category tag [clinical finding/body structure/procedure] matches what the term represents in context.
- Determine which number (0-{len(candidates)-1}) best matches the term's meaning in context.
- Reply -1 if none of the codes correctly match the term.
- Submit your response by entering the selected number only. Do not add any other text.

Your answer (number only):"""

        return prompt

    def _score_answer_tokens(
        self,
        answer_ids: torch.Tensor,
        first_token_logprobs: torch.Tensor,
        prompt_kv: tuple,
    ) -> float:
        """
        Compute log P(answer_ids | prompt) token-by-token using KV cache.

        Uses unambiguous token-by-token scoring: feed one token at a time,
        get distribution for next token. This avoids off-by-one errors that
        can occur with batch scoring depending on model implementation.

        Args:
            answer_ids: Tensor of shape [1, T] with answer token IDs
            first_token_logprobs: Log probs for first answer token (from prompt)
            prompt_kv: KV cache from prompt forward pass

        Returns:
            Sum of log probabilities for all answer tokens
        """
        # Score first answer token using cached prompt logits
        total_logp = first_token_logprobs[answer_ids[0, 0]].item()

        if answer_ids.shape[1] == 1:
            return total_logp

        # For remaining tokens, step through one at a time with KV cache
        past = prompt_kv
        for j in range(answer_ids.shape[1] - 1):
            # Feed current token to get distribution for next token
            current_token = answer_ids[:, j:j+1]
            out = self.model(input_ids=current_token, past_key_values=past, use_cache=True)
            past = out.past_key_values

            # Score the next token
            logits = out.logits[:, -1, :]
            logprobs = torch.log_softmax(logits, dim=-1)
            total_logp += logprobs[0, answer_ids[0, j + 1]].item()

        return total_logp

    @torch.inference_mode()
    def rerank(
        self,
        mention: str,
        candidates: List[Tuple[str, str]],
        context: str,
        section: str,
        confidence_threshold: float = 0.0,
    ) -> Tuple[Optional[str], float, int, float]:
        """
        Rerank candidates using sequence-level scoring.

        For each valid answer, computes log P(answer_tokens | prompt) by summing
        log probabilities of all tokens in the answer sequence. Uses token-by-token
        scoring with KV caching for unambiguous probability computation.

        Args:
            confidence_threshold: If best candidate prob < threshold, reject.
                                  Set to 0.0 to disable threshold-based rejection.

        Returns:
            (best_concept_id, confidence, selection_index, margin)
            - concept_id is None if model selects -1 or confidence < threshold
            - selection_index is -1 for rejection, otherwise 0 to len(candidates)-1
            - confidence is softmax probability over valid answers
            - margin is log(best) - log(second_best), more stable across different k
        """
        if not candidates:
            return None, 0.0, -1, 0.0

        if len(candidates) == 1:
            return candidates[0][0], 1.0, 0, float('inf')

        prompt = self.build_prompt(mention, candidates, context, section)

        # Build chat template
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt}
        ]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        # Tokenize prompt and run forward pass to get KV cache
        prompt_ids = self.tokenizer.encode(text, return_tensors="pt", add_special_tokens=False)
        prompt_ids = prompt_ids.to(self.model.device)

        prompt_outputs = self.model(input_ids=prompt_ids, use_cache=True)
        prompt_kv = prompt_outputs.past_key_values
        first_token_logprobs = torch.log_softmax(prompt_outputs.logits[0, -1, :], dim=-1)

        # Valid answers: -1 (reject), 0, 1, ..., len(candidates)-1
        valid_answers = [-1] + list(range(len(candidates)))

        # Score each answer using cached tokenizations
        answer_scores = []
        answer_values = []

        for ans_val in valid_answers:
            ans_str = str(ans_val)
            best_score = float('-inf')

            for prefix in [" ", ""]:
                ans_text = prefix + ans_str
                ans_ids = self._get_answer_ids(ans_text)
                if ans_ids is None:
                    continue

                score = self._score_answer_tokens(ans_ids, first_token_logprobs, prompt_kv)
                best_score = max(best_score, score)

            if best_score > float('-inf'):
                answer_scores.append(best_score)
                answer_values.append(ans_val)

        if not answer_scores:
            return candidates[0][0], 0.1, 0, 0.0

        # Softmax over log probs to get normalized probabilities
        scores_tensor = torch.tensor(answer_scores, device=self.model.device)
        probs = torch.softmax(scores_tensor, dim=-1)

        # Compute margin (log best - log second best) for stable confidence measure
        sorted_scores = sorted(answer_scores, reverse=True)
        margin = sorted_scores[0] - sorted_scores[1] if len(sorted_scores) > 1 else float('inf')

        # Find best non-rejection answer for threshold-based rejection
        candidate_probs = [(p.item(), v) for p, v in zip(probs, answer_values) if v >= 0]
        if candidate_probs:
            best_candidate_prob, best_candidate_idx = max(candidate_probs, key=lambda x: x[0])
        else:
            best_candidate_prob, best_candidate_idx = 0.0, 0

        # Select best answer (including -1)
        best_idx = probs.argmax().item()
        selection = answer_values[best_idx]
        confidence = probs[best_idx].item()

        # Apply threshold-based rejection if enabled
        if confidence_threshold > 0.0 and best_candidate_prob < confidence_threshold:
            return None, best_candidate_prob, -1, margin

        if selection == -1:
            return None, confidence, -1, margin

        if 0 <= selection < len(candidates):
            return candidates[selection][0], confidence, selection, margin

        return candidates[0][0], 0.1, 0, margin


def load_notes_text(notes_path: str) -> Dict[str, str]:
    """Load clinical notes into a dict mapping note_id -> text."""
    df = pd.read_csv(notes_path, dtype={"note_id": str})
    return dict(zip(df["note_id"].astype(str), df["text"].astype(str)))


def precompute_sections(note_texts: Dict[str, str]) -> Dict[str, List[Tuple[int, int, str]]]:
    """
    Precompute section boundaries for all notes.

    Returns dict mapping note_id -> list of (start, end, section_name) tuples.
    This is computed once upfront to avoid repeated regex matching.
    """
    return {nid: extract_section_spans(text) for nid, text in note_texts.items()}


def predict_cmd(
    linked_path: str,
    notes_path: str,
    terms_path: str,
    out_path: str,
    model_name: str,
    topk: int,
    load_in_4bit: bool,
    context_sentences: int,
    max_synonyms: int,
    confidence_threshold: float,
):
    """
    Run LLM reranking on linked predictions.

    Reads mentions with candidate concept IDs, uses the LLM to select the best
    concept for each mention, and writes results to output CSV.
    """
    print("Loading data...")
    df = pd.read_csv(linked_path, dtype={"note_id": str})

    if "mention" not in df.columns:
        raise ValueError("linked file must contain 'mention' column.")
    if "concept_candidates" not in df.columns:
        raise ValueError("linked file must contain 'concept_candidates' column.")

    # Load notes for context extraction
    print("Loading notes for context extraction...")
    note_texts = load_notes_text(notes_path)
    section_cache = precompute_sections(note_texts)

    concept_store = ConceptStore(terms_path, max_synonyms=max_synonyms)
    reranker = LLMReranker(model_name=model_name, load_in_4bit=load_in_4bit)

    print(f"Processing {len(df):,} rows...")

    out_rows = []
    rejection_count = 0

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Reranking"):
        note_id = str(row["note_id"])
        start = safe_int(row["start"])
        end = safe_int(row["end"])
        mention = clamp_str(row.get("mention"), 256)

        # Get candidates
        cids = split_pipe(row["concept_candidates"])[:topk]

        if not cids:
            out_rows.append({
                "note_id": note_id,
                "start": start,
                "end": end,
                "mention": mention,
                "concept_id": None,
                "confidence": 0.0,
                "selection": -1,
                "rejected": False,
                "section": "unknown",
                "context": "",
            })
            continue

        # Extract context and section for disambiguation
        note_text = note_texts.get(note_id, "")
        context = extract_context(note_text, start, end, context_sentences, context_sentences)
        section_spans = section_cache.get(note_id, [])
        section = get_section_for_offset(section_spans, start)

        # Build candidate list with text
        candidates = [(cid, concept_store.get_text(cid, include_id=False)) for cid in cids]

        # Rerank
        best_cid, confidence, selection, margin = reranker.rerank(
            mention, candidates, context, section,
            confidence_threshold=confidence_threshold,
        )

        is_rejected = (selection == -1)
        if is_rejected:
            rejection_count += 1

        out_rows.append({
            "note_id": note_id,
            "start": start,
            "end": end,
            "mention": mention,
            "concept_id": best_cid,
            "confidence": confidence,
            "margin": margin,
            "selection": selection,
            "rejected": is_rejected,
            "section": section,
            "context": context,
        })

    # Save results
    out_df = pd.DataFrame(out_rows)
    out_df.to_csv(out_path, index=False)

    print(f"\nWrote: {out_path} ({len(out_df):,} rows)")
    print(f"Rejections (-1): {rejection_count:,} ({100*rejection_count/len(out_df):.1f}%)")


def evaluate_cmd(
    linked_path: str,
    gold_path: str,
    notes_path: str,
    terms_path: str,
    out_path: str,
    model_name: str,
    topk: int,
    load_in_4bit: bool,
    max_samples: int,
    context_sentences: int,
    max_synonyms: int,
    confidence_threshold: float,
):
    """
    Run LLM reranking and evaluate against gold labels.

    Computes metrics including:
    - Retrieval recall: proportion of mentions where gold concept is in candidates
    - Overall accuracy: proportion of correct predictions
    - Accuracy when retrievable: accuracy only when gold is in candidate list
    - Rejection precision: when model rejects (-1), was gold actually missing?
    """
    print("Loading data...")
    linked = pd.read_csv(linked_path, dtype={"note_id": str})
    gold = pd.read_csv(gold_path, dtype={"note_id": str, "concept_id": str})

    # Merge to get gold labels
    gold = gold.rename(columns={"concept_id": "gold_concept_id"})
    df = linked.merge(
        gold[["note_id", "start", "end", "gold_concept_id"]],
        on=["note_id", "start", "end"],
        how="inner",
    )

    if max_samples and max_samples > 0 and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=42).reset_index(drop=True)
        print(f"Sampled {max_samples} rows for evaluation")

    # Load notes for context extraction
    print("Loading notes for context extraction...")
    note_texts = load_notes_text(notes_path)
    section_cache = precompute_sections(note_texts)

    concept_store = ConceptStore(terms_path, max_synonyms=max_synonyms)
    reranker = LLMReranker(model_name=model_name, load_in_4bit=load_in_4bit)

    print(f"Evaluating on {len(df):,} rows...")

    correct = 0
    total = 0
    gold_in_candidates = 0
    rejections = 0
    correct_rejections = 0  # When model rejects and gold wasn't in candidates
    results = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Evaluating"):
        mention = clamp_str(row.get("mention"), 256)
        gold_cid = str(row["gold_concept_id"])
        cids = split_pipe(row["concept_candidates"])[:topk]
        note_id = str(row["note_id"])
        start = safe_int(row["start"])
        end = safe_int(row["end"])

        if not cids:
            continue

        total += 1

        # Check if gold is in candidates (retrieval recall)
        gold_in_cands = gold_cid in cids
        if gold_in_cands:
            gold_in_candidates += 1

        # Extract context and section
        note_text = note_texts.get(note_id, "")
        context = extract_context(note_text, start, end, context_sentences, context_sentences)
        section_spans = section_cache.get(note_id, [])
        section = get_section_for_offset(section_spans, start)

        # Build candidates
        candidates = [(cid, concept_store.get_text(cid, include_id=False)) for cid in cids]

        # Rerank
        pred_cid, confidence, selection, margin = reranker.rerank(
            mention, candidates, context, section,
            confidence_threshold=confidence_threshold,
        )

        is_rejected = (selection == -1)
        if is_rejected:
            rejections += 1
            if not gold_in_cands:
                correct_rejections += 1

        is_correct = (pred_cid == gold_cid)
        if is_correct:
            correct += 1

        results.append({
            "note_id": note_id,
            "start": start,
            "end": end,
            "mention": mention,
            "gold_concept_id": gold_cid,
            "pred_concept_id": pred_cid,
            "correct": is_correct,
            "gold_in_candidates": gold_in_cands,
            "rejected": is_rejected,
            "selection": selection,
            "confidence": confidence,
            "margin": margin,
            "section": section,
            "context": context,
        })

    # Compute metrics
    accuracy = correct / total if total > 0 else 0
    retrieval_recall = gold_in_candidates / total if total > 0 else 0
    rejection_rate = rejections / total if total > 0 else 0

    # Accuracy only when gold is in candidates
    correct_when_retrievable = sum(
        1 for r in results if r["correct"] and r["gold_in_candidates"]
    )
    retrievable_count = sum(1 for r in results if r["gold_in_candidates"])
    acc_when_retrievable = correct_when_retrievable / retrievable_count if retrievable_count > 0 else 0

    # Rejection precision (when model rejects, was it right to?)
    rejection_precision = correct_rejections / rejections if rejections > 0 else 0

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"Total samples:                    {total:,}")
    print(f"Retrieval recall@{topk}:            {retrieval_recall:.4f}")
    print(f"Overall accuracy:                 {accuracy:.4f}")
    print(f"Accuracy (when gold in top-k):    {acc_when_retrievable:.4f}")
    print(f"Rejection rate (-1):              {rejection_rate:.4f} ({rejections}/{total})")
    print(f"Rejection precision:              {rejection_precision:.4f}")
    print("=" * 60)

    # Save detailed results
    if out_path:
        results_df = pd.DataFrame(results)
        results_df.to_csv(out_path, index=False)
        print(f"Detailed results saved to: {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="LLM-based SNOMED CT Concept Reranker"
    )
    subparsers = parser.add_subparsers(dest="cmd", required=True)

    # Predict command
    pred = subparsers.add_parser("predict", help="Run reranking on linked predictions")
    pred.add_argument("--linked", required=True, help="CSV with mentions and concept_candidates")
    pred.add_argument("--notes", required=True, help="CSV with note_id and text columns")
    pred.add_argument("--terms", required=True, help="Parquet with concept_id and term columns")
    pred.add_argument("--out", required=True, help="Output CSV path")
    pred.add_argument("--model", default="Qwen/Qwen2.5-32B-Instruct", help="Model name")
    pred.add_argument("--topk", type=int, default=10, help="Number of candidates to consider")
    pred.add_argument("--no-4bit", action="store_true", help="Disable 4-bit quantization")
    pred.add_argument("--context-sentences", type=int, default=1, help="Sentences before/after mention for context")
    pred.add_argument("--max-synonyms", type=int, default=3, help="Max synonyms to show per concept")
    pred.add_argument("--confidence-threshold", type=float, default=0.0, help="Reject if best candidate prob < threshold (0=disabled)")

    # Evaluate command
    eval_p = subparsers.add_parser("evaluate", help="Evaluate reranking against gold labels")
    eval_p.add_argument("--linked", required=True, help="CSV with mentions and concept_candidates")
    eval_p.add_argument("--gold", required=True, help="CSV with gold concept_id labels")
    eval_p.add_argument("--notes", required=True, help="CSV with note_id and text columns")
    eval_p.add_argument("--terms", required=True, help="Parquet with concept_id and term columns")
    eval_p.add_argument("--out", default=None, help="Output CSV for detailed results")
    eval_p.add_argument("--model", default="Qwen/Qwen2.5-32B-Instruct", help="Model name")
    eval_p.add_argument("--topk", type=int, default=10, help="Number of candidates to consider")
    eval_p.add_argument("--no-4bit", action="store_true", help="Disable 4-bit quantization")
    eval_p.add_argument("--max-samples", type=int, default=0, help="Max samples to evaluate (0=all)")
    eval_p.add_argument("--context-sentences", type=int, default=1, help="Sentences before/after mention for context")
    eval_p.add_argument("--max-synonyms", type=int, default=3, help="Max synonyms to show per concept")
    eval_p.add_argument("--confidence-threshold", type=float, default=0.0, help="Reject if best candidate prob < threshold (0=disabled)")

    args = parser.parse_args()

    if args.cmd == "predict":
        predict_cmd(
            linked_path=args.linked,
            notes_path=args.notes,
            terms_path=args.terms,
            out_path=args.out,
            model_name=args.model,
            topk=args.topk,
            load_in_4bit=not args.no_4bit,
            context_sentences=args.context_sentences,
            max_synonyms=args.max_synonyms,
            confidence_threshold=args.confidence_threshold,
        )
    elif args.cmd == "evaluate":
        evaluate_cmd(
            linked_path=args.linked,
            gold_path=args.gold,
            notes_path=args.notes,
            terms_path=args.terms,
            out_path=args.out,
            model_name=args.model,
            topk=args.topk,
            load_in_4bit=not args.no_4bit,
            max_samples=args.max_samples,
            context_sentences=args.context_sentences,
            max_synonyms=args.max_synonyms,
            confidence_threshold=args.confidence_threshold,
        )


if __name__ == "__main__":
    main()


# Example Usage:
#
# Predict (full pipeline)
#   python llm_reranker.py predict \
#       --linked data/linked_mentions.csv \
#       --notes data/notes.csv \
#       --terms data/concepts.parquet \
#       --out results/llm_reranked.csv \
#       --topk 10
#
# Evaluate on subset
#   python llm_reranker.py evaluate \
#       --linked data/linked_mentions.csv \
#       --gold data/gold_annotations.csv \
#       --notes data/notes.csv \
#       --terms data/concepts.parquet \
#       --out results/eval_details.csv \
#       --max-samples 500
#
# Use smaller model for limited GPU
#   python llm_reranker.py predict \
#       --linked data/linked_mentions.csv \
#       --notes data/notes.csv \
#       --terms data/concepts.parquet \
#       --out results/llm_reranked.csv \
#       --model "Qwen/Qwen2.5-7B-Instruct"
