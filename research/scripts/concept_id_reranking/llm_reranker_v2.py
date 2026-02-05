#!/usr/bin/env python3
"""
LLM-based Concept Reranker v2 for SNOMED CT Entity Linking

Based on "LLM as Entity Disambiguator for Biomedical Entity-Linking" (ACL 2025)
by Christophe Ye and Cassie Mitchell.

Key improvements over v1:
1. Simpler prompting - direct output format, no complex reasoning
2. Few-shot in-context learning with FAISS similarity search
3. Optimized for Qwen2.5-7B-Instruct (paper's recommended open-source model)

Usage:
    # Predict with few-shot examples
    python llm_reranker_v2.py predict \
        --linked data/linked_mentions.csv \
        --notes data/notes.csv \
        --terms data/concepts.parquet \
        --out results/llm_reranked.csv \
        --train-linked data/train_linked.csv \
        --train-gold data/train_gold.csv \
        --few-shot 3

    # Evaluate
    python llm_reranker_v2.py evaluate \
        --linked data/linked_mentions.csv \
        --gold data/gold_annotations.csv \
        --notes data/notes.csv \
        --terms data/concepts.parquet \
        --out results/eval_details.csv
"""

from __future__ import annotations

import argparse
import json
import math
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# Optional: Qdrant for few-shot example retrieval
try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, VectorParams, PointStruct
    HAS_QDRANT = True
except ImportError:
    HAS_QDRANT = False

# Optional: KRISSBERT/SapBERT for embedding (same as linker)
try:
    from transformers import AutoModel, AutoTokenizer as EmbedTokenizer
    HAS_EMBED_MODEL = True
except ImportError:
    HAS_EMBED_MODEL = False


# === Section Detection (from v1) ===

SECTION_HEADERS = [
    "chief complaint:", "history of present illness:", "past medical history:",
    "medications on admission:", "allergies:", "social history:", "family history:",
    "physical exam:", "pertinent results:", "brief hospital course:",
    "discharge medications:", "discharge disposition:", "discharge diagnosis:",
    "discharge condition:", "discharge instructions:", "followup instructions:",
    "admission date:", "attending:", "major surgical or invasive procedure:",
    "impression:", "facility:",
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


# === Context Extraction (from v1) ===

def extract_context_window(text: str, start: int, end: int, window: int = 100) -> str:
    """
    Extract context around mention with character window.
    Marks the mention with brackets.
    """
    if not text:
        return ""

    # Get window boundaries
    ctx_start = max(0, start - window)
    ctx_end = min(len(text), end + window)

    # Extract context
    before = text[ctx_start:start]
    mention = text[start:end]
    after = text[end:ctx_end]

    # Clean up partial words at boundaries
    if ctx_start > 0:
        first_space = before.find(' ')
        if first_space > 0:
            before = before[first_space:].lstrip()

    if ctx_end < len(text):
        last_space = after.rfind(' ')
        if last_space > 0:
            after = after[:last_space].rstrip()

    return f"{before}[{mention}]{after}"


# === Concept Store (simplified from v1) ===

class ConceptStore:
    """
    Loads SNOMED CT concept metadata and provides formatted descriptions.
    """

    FSN_TYPE = "900000000000003001"

    def __init__(self, parquet_path: str, max_synonyms: int = 2):
        self.max_synonyms = max_synonyms

        df = pd.read_parquet(parquet_path)
        df["concept_id"] = df["concept_id"].astype(str)
        df["term"] = df["term"].astype(str)
        if "desc_type_id" in df.columns:
            df["desc_type_id"] = df["desc_type_id"].astype(str)

        # Get primary term (FSN)
        self.primary: Dict[str, str] = {}
        if "desc_type_id" in df.columns:
            fsn_df = df[df["desc_type_id"] == self.FSN_TYPE].drop_duplicates(subset=["concept_id"])
            for _, row in fsn_df.iterrows():
                cid = str(row["concept_id"])
                clean = re.sub(r"\s*\([^)]+\)$", "", str(row["term"]).strip()).strip()
                self.primary[cid] = clean
        else:
            for cid, g in df.groupby("concept_id"):
                term = g["term"].iloc[0]
                clean = re.sub(r"\s*\([^)]+\)$", "", str(term).strip()).strip()
                self.primary[str(cid)] = clean

        # Get semantic tag
        self.semantic_tag: Dict[str, str] = {}
        if "semantic_tag" in df.columns:
            for cid, g in df.groupby("concept_id"):
                tag = g["semantic_tag"].dropna().iloc[0] if not g["semantic_tag"].dropna().empty else None
                if tag:
                    self.semantic_tag[str(cid)] = str(tag).lower()

        # Get synonyms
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

    def get_description(self, concept_id: str) -> str:
        """Get formatted concept description for prompt."""
        cid = str(concept_id)
        primary = self.primary.get(cid, f"Concept {cid}")
        tag = self.semantic_tag.get(cid, "")
        syns = self.synonyms.get(cid, [])

        result = primary
        if tag:
            result = f"{result} ({tag})"
        if syns:
            result = f"{result} [synonyms: {', '.join(syns)}]"

        return result


# === Few-Shot Example Store (uses existing snomed_krissbert_v2 collection) ===

# Uses the existing collection - training examples are indexed with source="train_prototype"
DEFAULT_COLLECTION = "snomed_krissbert_v2_w20"
EMBED_MODEL_NAME = "microsoft/BiomedNLP-KRISSBERT-PubMed-UMLS-EL"

# Entity markers (same as indexer)
ENT_START = "<ENT>"
ENT_END = "</ENT>"


class FewShotStore:
    """
    Retrieves similar training examples from existing Qdrant collection.
    Uses source="train_prototype" filter to get training mentions with context.
    No separate index needed - reuses snomed_krissbert_v2.
    """

    def __init__(
        self,
        concept_store: ConceptStore,
        qdrant_url: str = "http://localhost:6333",
        collection_name: str = DEFAULT_COLLECTION,
        embedding_model: str = EMBED_MODEL_NAME,
    ):
        if not HAS_QDRANT:
            raise RuntimeError("qdrant-client required. Install: pip install qdrant-client")
        if not HAS_EMBED_MODEL:
            raise RuntimeError("transformers required for embedding")

        self.concept_store = concept_store
        self.collection_name = collection_name

        # Connect to Qdrant
        self.client = QdrantClient(url=qdrant_url, timeout=120)

        # Check collection exists
        try:
            info = self.client.get_collection(collection_name)
            print(f"Using existing collection: {collection_name} ({info.points_count:,} points)")
        except Exception as e:
            raise RuntimeError(f"Collection {collection_name} not found. Run the indexer first.") from e

        # Load KRISSBERT model (same as indexer)
        print(f"Loading embedding model: {embedding_model}")
        self.embed_tokenizer = EmbedTokenizer.from_pretrained(embedding_model)
        self.embed_model = AutoModel.from_pretrained(embedding_model)
        self.embed_model.eval()
        if torch.cuda.is_available():
            self.embed_model = self.embed_model.cuda()

        # Add entity markers to tokenizer
        special_tokens = [ENT_START, ENT_END]
        existing = set(self.embed_tokenizer.get_vocab().keys())
        to_add = [t for t in special_tokens if t not in existing]
        if to_add:
            self.embed_tokenizer.add_special_tokens({"additional_special_tokens": to_add})
            self.embed_model.resize_token_embeddings(len(self.embed_tokenizer))

    def _embed_text(self, text: str) -> np.ndarray:
        """Embed text using KRISSBERT (CLS token pooling)."""
        device = next(self.embed_model.parameters()).device

        # Wrap with entity markers (same as indexer)
        wrapped = f"{ENT_START} {text} {ENT_END}"

        inputs = self.embed_tokenizer(
            [wrapped],
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            outputs = self.embed_model(**inputs)
            embedding = outputs.last_hidden_state[:, 0, :]
            embedding = torch.nn.functional.normalize(embedding, p=2, dim=1)

        return embedding.cpu().numpy()[0]

    def get_similar_examples(
        self,
        mention: str,
        context: str,
        k: int = 3,
        exclude_gold_cid: Optional[str] = None,
    ) -> List[Dict]:
        """
        Retrieve k most similar training examples from existing collection.

        Filters by source="train_prototype" to get training mentions with context.

        Args:
            mention: The mention text
            context: Context around the mention (not used for embedding)
            k: Number of examples to retrieve
            exclude_gold_cid: Exclude examples with this gold concept

        Returns:
            List of example dicts with keys: mention, context, gold_concept_id, description
        """
        from qdrant_client.models import Filter, FieldCondition, MatchValue

        # Embed query
        query_emb = self._embed_text(mention)

        # Search with filter for train_prototype source
        # Using query_points (newer API) instead of search
        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_emb.tolist(),
            query_filter=Filter(
                must=[FieldCondition(key="source", match=MatchValue(value="train_prototype"))]
            ),
            limit=k * 3,  # Get extra to filter
            with_payload=True,
        )

        examples = []
        for hit in results.points:
            payload = hit.payload
            concept_id = payload.get("concept_id")

            # Skip if same concept (for fair evaluation)
            if exclude_gold_cid and concept_id == exclude_gold_cid:
                continue

            # Extract context from index_text if available
            index_text = payload.get("index_text", "")
            term = payload.get("term", "")

            examples.append({
                "mention": term,
                "context": index_text,  # Contains the full context with markers
                "gold_concept_id": concept_id,
                "description": self.concept_store.get_description(concept_id),
            })

            if len(examples) >= k:
                break

        return examples


# === LLM Reranker v2 ===

# System prompt based on the paper (adapted for SNOMED CT)
# Paper: "You are a professional data annotator and curator. Your task is to identify
# the correct entity for a given mention based on the provided context and the
# descriptions of {number_candidates} candidate entities."
SYSTEM_PROMPT = """You are a professional data annotator and curator. Your task is to identify the correct SNOMED CT concept for a given mention based on the provided context and the descriptions of the candidate concepts."""


def build_user_prompt(
    mention: str,
    context: str,
    candidates: List[Tuple[str, str]],
    few_shot_examples: Optional[List[Dict]] = None,
) -> str:
    """
    Build user prompt following the paper's format.

    Paper format for few-shot examples:
        "Mention {i}: {mention_text} || Context: {context} || Correct CUI: {gold}"

    Paper format for query:
        "This is the specific mention that needs to be linked to the correct entity: {mention}
         Here is the context where the mention appears:: {context}"

    We adapt to use numbered selection (more reliable than asking LLM to output concept IDs).
    """
    prompt_parts = []

    # Few-shot examples (if provided) - following paper's inline format
    if few_shot_examples:
        prompt_parts.append("Here are examples of correct entity linking annotations:\n")
        for i, ex in enumerate(few_shot_examples, 1):
            # Paper format: "Mention {i}: {text} || Context: {ctx} || Correct CUI: {gold}"
            prompt_parts.append(
                f"Mention {i}: {ex['mention']} || Context: {ex['context']} || "
                f"Correct concept: {ex['gold_concept_id']} ({ex['description']})"
            )
        prompt_parts.append("\n---\n")

    # Current task - following paper's format
    prompt_parts.append(
        f"This is the specific mention that needs to be linked to the correct entity: {mention}"
    )
    prompt_parts.append(f"Here is the context where the mention appears: {context}\n")

    # Candidate concepts with descriptions
    # Paper format: "{entity.name} ({entity.aliases}) [{entity.definition}]"
    prompt_parts.append("Candidate concepts:")
    for i, (cid, desc) in enumerate(candidates):
        prompt_parts.append(f"  {i}. [{cid}] {desc}")

    # Output instruction - we use index-based selection (more reliable)
    prompt_parts.append("")
    prompt_parts.append(
        "Select the candidate number (0, 1, 2, ...) that best matches the mention in context. "
        "If none of the candidates are correct, respond with -1."
    )
    prompt_parts.append('Return your answer as JSON: {"selection": <number>}')

    return "\n".join(prompt_parts)


class LLMRerankerV2:
    """
    LLM-based reranker using the paper's simpler prompting approach.

    Key differences from v1:
    1. Direct generation (greedy decode) instead of probability scoring
    2. Simpler prompts without complex reasoning chains
    3. Support for few-shot in-context learning
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-7B-Instruct",
        load_in_4bit: bool = True,
        device_map: str = "auto",
    ):
        print(f"Loading model: {model_name}")

        if load_in_4bit:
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
        print("Model loaded successfully")

    @torch.inference_mode()
    def rerank(
        self,
        mention: str,
        context: str,
        candidates: List[Tuple[str, str]],
        few_shot_examples: Optional[List[Dict]] = None,
    ) -> Tuple[Optional[str], int, str]:
        """
        Rerank candidates using direct generation.

        Args:
            mention: The medical term
            context: Surrounding context with mention marked
            candidates: List of (concept_id, description) tuples
            few_shot_examples: Optional few-shot examples from training

        Returns:
            (best_concept_id, selection_index, raw_output)
            - concept_id is None if model rejects or invalid output
            - selection_index is -1 for rejection, otherwise 0 to len(candidates)-1
        """
        if not candidates:
            return None, -1, ""

        if len(candidates) == 1:
            return candidates[0][0], 0, "0"

        # Build prompt
        user_prompt = build_user_prompt(mention, context, candidates, few_shot_examples)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        # Tokenize and generate
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=10,  # Only need a number
            do_sample=False,   # Greedy decoding for determinism
            pad_token_id=self.tokenizer.eos_token_id,
        )

        # Decode response
        generated = outputs[0][inputs["input_ids"].shape[1]:]
        response = self.tokenizer.decode(generated, skip_special_tokens=True).strip()

        # Parse response - try JSON first, then fallback to regex
        selection = None

        # Try JSON parsing: {"selection": N}
        json_match = re.search(r'\{\s*"selection"\s*:\s*(-?\d+)\s*\}', response)
        if json_match:
            selection = int(json_match.group(1))
        else:
            # Fallback: extract first number from response
            num_match = re.search(r'-?\d+', response)
            if num_match:
                selection = int(num_match.group())

        if selection is None:
            # No valid number found, fallback to first candidate
            return candidates[0][0], 0, response

        if selection == -1:
            return None, -1, response

        if 0 <= selection < len(candidates):
            return candidates[selection][0], selection, response

        # Invalid selection, fallback to first
        return candidates[0][0], 0, response


# === Utility Functions ===

def load_notes_text(notes_path: str) -> Dict[str, str]:
    """Load clinical notes into a dict mapping note_id -> text."""
    df = pd.read_csv(notes_path, dtype={"note_id": str})
    return dict(zip(df["note_id"].astype(str), df["text"].astype(str)))


def safe_int(x, default=0) -> int:
    """Convert to int, returning default if conversion fails."""
    try:
        return int(x)
    except Exception:
        return default


def split_pipe(s) -> List[str]:
    """Split pipe-separated string into list."""
    if s is None or (isinstance(s, float) and math.isnan(s)):
        return []
    s = str(s)
    return s.split("|") if s else []


# === Commands ===

def predict_cmd(
    linked_path: str,
    notes_path: str,
    terms_path: str,
    out_path: str,
    model_name: str,
    topk: int,
    load_in_4bit: bool,
    context_window: int,
    few_shot_k: int,
    qdrant_url: str,
    qdrant_collection: str,
):
    """Run LLM reranking on linked predictions."""
    print("Loading data...")
    df = pd.read_csv(linked_path, dtype={"note_id": str})

    if "mention" not in df.columns:
        raise ValueError("linked file must contain 'mention' column")
    if "concept_candidates" not in df.columns:
        raise ValueError("linked file must contain 'concept_candidates' column")

    # Load notes
    print("Loading notes...")
    note_texts = load_notes_text(notes_path)

    # Precompute sections
    section_cache = {nid: extract_section_spans(text) for nid, text in note_texts.items()}

    # Load concept store
    concept_store = ConceptStore(terms_path)

    # Load few-shot store (uses existing snomed_krissbert_v2 collection)
    few_shot_store = None
    if few_shot_k > 0:
        few_shot_store = FewShotStore(
            concept_store,
            qdrant_url=qdrant_url,
            collection_name=qdrant_collection,
        )

    # Load reranker
    reranker = LLMRerankerV2(model_name=model_name, load_in_4bit=load_in_4bit)

    print(f"Processing {len(df):,} rows...")

    out_rows = []
    rejection_count = 0

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Reranking"):
        note_id = str(row["note_id"])
        start = safe_int(row["start"])
        end = safe_int(row["end"])
        mention = str(row.get("mention", ""))[:256]

        # Get candidates
        cids = split_pipe(row["concept_candidates"])[:topk]

        if not cids:
            out_rows.append({
                "note_id": note_id,
                "start": start,
                "end": end,
                "mention": mention,
                "concept_id": None,
                "selection": -1,
                "rejected": False,
                "section": "unknown",
                "context": "",
            })
            continue

        # Extract context
        note_text = note_texts.get(note_id, "")
        context = extract_context_window(note_text, start, end, context_window)
        section_spans = section_cache.get(note_id, [])
        section = get_section_for_offset(section_spans, start)

        # Build candidates with descriptions
        candidates = [(cid, concept_store.get_description(cid)) for cid in cids]

        # Get few-shot examples
        few_shot_examples = None
        if few_shot_store:
            few_shot_examples = few_shot_store.get_similar_examples(
                mention, context, k=few_shot_k
            )

        # Rerank
        best_cid, selection, raw_output = reranker.rerank(
            mention, context, candidates, few_shot_examples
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
            "selection": selection,
            "rejected": is_rejected,
            "section": section,
            "context": context,
            "raw_output": raw_output,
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
    out_path: Optional[str],
    model_name: str,
    topk: int,
    load_in_4bit: bool,
    max_samples: int,
    context_window: int,
    few_shot_k: int,
    qdrant_url: str,
    qdrant_collection: str,
):
    """Evaluate reranking against gold labels."""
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

    # Load notes
    print("Loading notes...")
    note_texts = load_notes_text(notes_path)
    section_cache = {nid: extract_section_spans(text) for nid, text in note_texts.items()}

    # Load concept store
    concept_store = ConceptStore(terms_path)

    # Load few-shot store (uses existing snomed_krissbert_v2 collection)
    few_shot_store = None
    if few_shot_k > 0:
        few_shot_store = FewShotStore(
            concept_store,
            qdrant_url=qdrant_url,
            collection_name=qdrant_collection,
        )

    # Load reranker
    reranker = LLMRerankerV2(model_name=model_name, load_in_4bit=load_in_4bit)

    print(f"Evaluating on {len(df):,} rows...")

    correct = 0
    total = 0
    gold_in_candidates = 0
    rejections = 0
    correct_rejections = 0
    results = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Evaluating"):
        mention = str(row.get("mention", ""))[:256]
        gold_cid = str(row["gold_concept_id"])
        cids = split_pipe(row["concept_candidates"])[:topk]
        note_id = str(row["note_id"])
        start = safe_int(row["start"])
        end = safe_int(row["end"])

        if not cids:
            continue

        total += 1

        # Check retrieval recall
        gold_in_cands = gold_cid in cids
        if gold_in_cands:
            gold_in_candidates += 1

        # Extract context
        note_text = note_texts.get(note_id, "")
        context = extract_context_window(note_text, start, end, context_window)
        section_spans = section_cache.get(note_id, [])
        section = get_section_for_offset(section_spans, start)

        # Build candidates
        candidates = [(cid, concept_store.get_description(cid)) for cid in cids]

        # Get few-shot examples (exclude current gold for fair evaluation)
        few_shot_examples = None
        if few_shot_store:
            few_shot_examples = few_shot_store.get_similar_examples(
                mention, context, k=few_shot_k, exclude_gold_cid=gold_cid
            )

        # Rerank
        pred_cid, selection, raw_output = reranker.rerank(
            mention, context, candidates, few_shot_examples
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
            "section": section,
            "context": context,
            "raw_output": raw_output,
        })

    # Compute metrics
    accuracy = correct / total if total > 0 else 0
    retrieval_recall = gold_in_candidates / total if total > 0 else 0
    rejection_rate = rejections / total if total > 0 else 0

    # Accuracy when gold is in candidates
    correct_when_retrievable = sum(
        1 for r in results if r["correct"] and r["gold_in_candidates"]
    )
    retrievable_count = sum(1 for r in results if r["gold_in_candidates"])
    acc_when_retrievable = correct_when_retrievable / retrievable_count if retrievable_count > 0 else 0

    # Rejection precision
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
        description="LLM-based SNOMED CT Concept Reranker v2 (based on ACL 2025 paper)"
    )
    subparsers = parser.add_subparsers(dest="cmd", required=True)

    # Common arguments
    def add_common_args(p):
        p.add_argument("--linked", required=True, help="CSV with mentions and concept_candidates")
        p.add_argument("--notes", required=True, help="CSV with note_id and text columns")
        p.add_argument("--terms", required=True, help="Parquet with concept_id and term columns")
        p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct", help="Model name (default: 7B)")
        p.add_argument("--topk", type=int, default=10, help="Number of candidates to consider")
        p.add_argument("--no-4bit", action="store_true", help="Disable 4-bit quantization")
        p.add_argument("--context-window", type=int, default=100, help="Context window in characters")
        # Few-shot learning (uses existing snomed_krissbert_v2 collection with source=train_prototype)
        p.add_argument("--few-shot", type=int, default=0, help="Number of few-shot examples (0=disabled)")
        p.add_argument("--qdrant-url", default="http://localhost:6333", help="Qdrant server URL")
        p.add_argument("--qdrant-collection", default=DEFAULT_COLLECTION, help="Qdrant collection name")

    # Predict command
    pred = subparsers.add_parser("predict", help="Run reranking on linked predictions")
    add_common_args(pred)
    pred.add_argument("--out", required=True, help="Output CSV path")

    # Evaluate command
    eval_p = subparsers.add_parser("evaluate", help="Evaluate reranking against gold labels")
    add_common_args(eval_p)
    eval_p.add_argument("--gold", required=True, help="CSV with gold concept_id labels")
    eval_p.add_argument("--out", default=None, help="Output CSV for detailed results")
    eval_p.add_argument("--max-samples", type=int, default=0, help="Max samples to evaluate (0=all)")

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
            context_window=args.context_window,
            few_shot_k=args.few_shot,
            qdrant_url=args.qdrant_url,
            qdrant_collection=args.qdrant_collection,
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
            context_window=args.context_window,
            few_shot_k=args.few_shot,
            qdrant_url=args.qdrant_url,
            qdrant_collection=args.qdrant_collection,
        )


if __name__ == "__main__":
    main()


# Example Usage:
#
# Predict without few-shot (simpler, faster):
#   python llm_reranker_v2.py predict \
#       --linked data/linked_mentions.csv \
#       --notes data/notes.csv \
#       --terms data/concepts.parquet \
#       --out results/llm_reranked.csv \
#       --topk 10
#
# Predict with few-shot examples (uses existing snomed_krissbert_v2 collection):
#   python llm_reranker_v2.py predict \
#       --linked data/linked_mentions.csv \
#       --notes data/notes.csv \
#       --terms data/concepts.parquet \
#       --out results/llm_reranked.csv \
#       --few-shot 3
#
# Evaluate on subset:
#   python llm_reranker_v2.py evaluate \
#       --linked data/linked_mentions.csv \
#       --gold data/gold_annotations.csv \
#       --notes data/notes.csv \
#       --terms data/concepts.parquet \
#       --out results/eval_details.csv \
#       --max-samples 500
#
# Use larger model for better accuracy (requires more VRAM):
#   python llm_reranker_v2.py predict \
#       --linked data/linked_mentions.csv \
#       --notes data/notes.csv \
#       --terms data/concepts.parquet \
#       --out results/llm_reranked.csv \
#       --model "Qwen/Qwen2.5-32B-Instruct"
