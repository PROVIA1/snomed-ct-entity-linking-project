#!/usr/bin/env python3
"""
Qwen3-Reranker-8B for SNOMED CT Entity Linking - Version 2

Improved version that uses score combination strategies instead of
direct replacement, preventing the cross-encoder from hurting
correct bi-encoder predictions.

Strategies:
1. COMBINE: Weighted combination of bi-encoder and cross-encoder scores
2. SELECTIVE: Only rerank when bi-encoder confidence is low
3. ADAPTIVE: Weight cross-encoder contribution by bi-encoder uncertainty
"""

from __future__ import annotations

import argparse
import math
import re
from typing import Dict, List, Optional, Tuple

import pandas as pd
import torch
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Section parsing
# ---------------------------------------------------------------------------

SECTION_HEADERS = [
    "chief complaint:", "history of present illness:", "past medical history:",
    "medications on admission:", "allergies:", "social history:", "family history:",
    "physical exam:", "pertinent results:", "brief hospital course:",
    "discharge medications:", "discharge disposition:", "discharge diagnosis:",
    "discharge condition:", "discharge instructions:", "followup instructions:",
    "admission date:", "attending:", "major surgical or invasive procedure:",
    "impression:", "facility:", "labs:", "imaging:", "studies:", "vitals:",
]


def build_section_regex():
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
    if not text:
        return []
    spans = []
    for m in SECTION_RE.finditer(text):
        header = m.group(1).strip().lower()
        spans.append((m.start(), m.end(), header))
    spans.sort(key=lambda x: x[0])
    return spans


def get_section_for_offset(section_spans: List[Tuple[int, int, str]], offset: int) -> str:
    if not section_spans:
        return "unknown"
    section = "unknown"
    for start, end, name in section_spans:
        if start <= offset:
            section = name
        else:
            break
    return section


def extract_context_window(text: str, start: int, end: int, window: int = 50) -> str:
    """Extract context window around mention."""
    if not text:
        return ""
    ctx_start = max(0, start - window)
    ctx_end = min(len(text), end + window)

    before = text[ctx_start:start].strip()
    mention = text[start:end]
    after = text[end:ctx_end].strip()

    return f"{before} [{mention}] {after}"


def split_pipe(s: Optional[str]) -> List[str]:
    if s is None or (isinstance(s, float) and math.isnan(s)):
        return []
    s = str(s)
    return s.split("|") if s else []


def split_pipe_float(s: Optional[str]) -> List[float]:
    parts = split_pipe(s)
    return [float(p) for p in parts if p]


# ---------------------------------------------------------------------------
# Concept store
# ---------------------------------------------------------------------------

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
    """Load and format SNOMED CT concept descriptions."""

    FSN_TYPE = "900000000000003001"

    def __init__(self, parquet_path: str, max_synonyms: int = 5):
        self.max_synonyms = max_synonyms

        df = pd.read_parquet(parquet_path)
        df["concept_id"] = df["concept_id"].astype(str)
        df["term"] = df["term"].astype(str)
        if "desc_type_id" in df.columns:
            df["desc_type_id"] = df["desc_type_id"].astype(str)

        # Get semantic tags
        self.category: Dict[str, str] = {}
        self.original_tag: Dict[str, str] = {}
        if "semantic_tag" in df.columns:
            for cid, g in df.groupby("concept_id"):
                tag = g["semantic_tag"].dropna().iloc[0] if not g["semantic_tag"].dropna().empty else None
                if tag:
                    tag_lower = str(tag).lower()
                    self.original_tag[str(cid)] = tag_lower
                    self.category[str(cid)] = TAG_TO_CATEGORY.get(tag_lower, tag_lower)

        # Get FSN (primary term)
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
                        if len(terms) >= self.max_synonyms:
                            break
                self.synonyms[cid] = terms

    def get_text(self, concept_id: str) -> str:
        """Get formatted concept description for reranking."""
        cid = str(concept_id)
        primary = self.primary.get(cid)

        if not primary:
            return f"Concept {cid}"

        cat = self.category.get(cid)
        orig_tag = self.original_tag.get(cid)
        syns = self.synonyms.get(cid, [])

        result = primary
        if cat:
            if orig_tag and orig_tag != cat:
                result = f"{primary} [{cat}: {orig_tag}]"
            else:
                result = f"{primary} [{cat}]"
        if syns:
            result = f"{result} (synonyms: {', '.join(syns)})"

        return result


# ---------------------------------------------------------------------------
# Qwen3 Reranker
# ---------------------------------------------------------------------------

PREFIX = (
    '<|im_start|>system\n'
    'Judge whether the Document meets the requirements based on the Query '
    'and the Instruct provided. Note that the answer can only be "yes" or '
    '"no".<|im_end|>\n'
    '<|im_start|>user\n'
)
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

QUERY_TEMPLATE = "{prefix}<Instruct>: {instruction}\n<Query>: {query}\n"
DOCUMENT_TEMPLATE = "<Document>: {doc}{suffix}"

INSTRUCTION = (
    "Given a medical term from a clinical note with its surrounding context, "
    "determine if the SNOMED CT concept correctly matches the meaning of the term."
)


class Qwen3Reranker:
    """
    Qwen3-Reranker-8B using transformers with yes/no token logit scoring.

    Uses bitsandbytes 4-bit quantization to fit on 16GB GPUs.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-Reranker-8B",
        load_in_4bit: bool = True,
    ):
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        print(f"Loading model: {model_name} (4-bit={load_in_4bit})")

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True, padding_side="left"
        )

        quant_config = None
        if load_in_4bit:
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
            )

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=quant_config,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
        self.model.eval()

        # Get yes/no token IDs
        self.yes_token_id = self.tokenizer.convert_tokens_to_ids("yes")
        self.no_token_id = self.tokenizer.convert_tokens_to_ids("no")
        print(f"Token IDs — yes: {self.yes_token_id}, no: {self.no_token_id}")
        print("Model loaded successfully")

    def _format_pair(self, query_text: str, doc_text: str) -> str:
        """Format a single query-document pair using the official template."""
        return (
            QUERY_TEMPLATE.format(prefix=PREFIX, instruction=INSTRUCTION, query=query_text)
            + DOCUMENT_TEMPLATE.format(doc=doc_text, suffix=SUFFIX)
        )

    @torch.no_grad()
    def score_pairs(self, texts: List[str]) -> List[float]:
        """Score a list of formatted query-document pair strings."""
        scores = []
        for text in texts:
            inputs = self.tokenizer(
                text, return_tensors="pt", truncation=True, max_length=1024
            ).to(self.model.device)
            outputs = self.model(**inputs)
            logits = outputs.logits[0, -1, :]  # last token logits
            yes_no_logits = logits[[self.no_token_id, self.yes_token_id]]
            probs = torch.softmax(yes_no_logits.float(), dim=0)
            scores.append(probs[1].item())  # P(yes)
        return scores

    def score_candidates(
        self,
        mention: str,
        context: str,
        section: str,
        candidates: List[Tuple[str, str]],
    ) -> List[Tuple[str, float]]:
        """Score all candidates for a mention."""
        if not candidates:
            return []

        if len(candidates) == 1:
            return [(candidates[0][0], 1.0)]

        query_text = f"Medical term: '{mention}' | Section: {section} | Context: {context}"
        texts = [self._format_pair(query_text, desc) for _, desc in candidates]
        scores = self.score_pairs(texts)
        return [(cid, score) for (cid, _), score in zip(candidates, scores)]


# ---------------------------------------------------------------------------
# Reranking strategies
# ---------------------------------------------------------------------------

def combine_scores(
    bienc_scores: Dict[str, float],
    crossenc_scores: Dict[str, float],
    alpha: float = 0.7,
) -> List[Tuple[str, float]]:
    """
    Strategy 1: COMBINE
    Weighted combination: combined = alpha * bienc + (1-alpha) * crossenc
    Higher alpha = trust bi-encoder more
    """
    combined = []
    for cid in bienc_scores:
        bs = bienc_scores.get(cid, 0.0)
        cs = crossenc_scores.get(cid, 0.5)
        combined.append((cid, alpha * bs + (1 - alpha) * cs))
    combined.sort(key=lambda x: x[1], reverse=True)
    return combined


def selective_rerank(
    bienc_scores: Dict[str, float],
    crossenc_scores: Dict[str, float],
    confidence_threshold: float = 0.95,
) -> List[Tuple[str, float]]:
    """
    Strategy 2: SELECTIVE
    Only use cross-encoder if bi-encoder top-1 confidence < threshold.
    Otherwise keep bi-encoder ranking.
    """
    bienc_sorted = sorted(bienc_scores.items(), key=lambda x: x[1], reverse=True)
    top1_score = bienc_sorted[0][1] if bienc_sorted else 0.0

    if top1_score >= confidence_threshold:
        # High confidence - keep bi-encoder ranking
        return bienc_sorted
    else:
        # Low confidence - use cross-encoder
        crossenc_sorted = sorted(crossenc_scores.items(), key=lambda x: x[1], reverse=True)
        return crossenc_sorted


def adaptive_combine(
    bienc_scores: Dict[str, float],
    crossenc_scores: Dict[str, float],
    min_alpha: float = 0.3,
    max_alpha: float = 0.9,
) -> List[Tuple[str, float]]:
    """
    Strategy 3: ADAPTIVE
    Adapt alpha based on bi-encoder confidence:
    - High confidence (top score > 0.99): alpha = max_alpha (trust bi-encoder)
    - Low confidence (top score < 0.9): alpha = min_alpha (trust cross-encoder more)
    """
    bienc_sorted = sorted(bienc_scores.items(), key=lambda x: x[1], reverse=True)
    top1_score = bienc_sorted[0][1] if bienc_sorted else 0.0

    # Linear interpolation based on confidence
    conf_range = (0.99 - 0.9)  # confidence range for interpolation
    if top1_score >= 0.99:
        alpha = max_alpha
    elif top1_score <= 0.9:
        alpha = min_alpha
    else:
        t = (top1_score - 0.9) / conf_range
        alpha = min_alpha + t * (max_alpha - min_alpha)

    return combine_scores(bienc_scores, crossenc_scores, alpha)


def margin_based_rerank(
    bienc_scores: Dict[str, float],
    crossenc_scores: Dict[str, float],
    margin_threshold: float = 0.02,
) -> List[Tuple[str, float]]:
    """
    Strategy 4: MARGIN
    Only use cross-encoder if margin between bi-encoder top-2 is small.
    When bi-encoder is uncertain (close scores), cross-encoder can help.
    """
    bienc_sorted = sorted(bienc_scores.items(), key=lambda x: x[1], reverse=True)

    if len(bienc_sorted) < 2:
        return bienc_sorted

    top1_score = bienc_sorted[0][1]
    top2_score = bienc_sorted[1][1]
    margin = top1_score - top2_score

    if margin >= margin_threshold:
        # Clear winner - keep bi-encoder ranking
        return bienc_sorted
    else:
        # Close race - use cross-encoder to decide
        crossenc_sorted = sorted(crossenc_scores.items(), key=lambda x: x[1], reverse=True)
        return crossenc_sorted


STRATEGIES = {
    "combine": combine_scores,
    "selective": selective_rerank,
    "adaptive": adaptive_combine,
    "margin": margin_based_rerank,
    "crossenc_only": lambda b, c, **kw: sorted(c.items(), key=lambda x: x[1], reverse=True),
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_notes_text(notes_path: str) -> Dict[str, str]:
    df = pd.read_csv(notes_path, dtype={"note_id": str})
    return dict(zip(df["note_id"].astype(str), df["text"].astype(str)))


def precompute_sections(note_texts: Dict[str, str]) -> Dict[str, List[Tuple[int, int, str]]]:
    return {nid: extract_section_spans(text) for nid, text in note_texts.items()}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Qwen3-Reranker-8B v2 with score combination strategies")
    subparsers = parser.add_subparsers(dest="cmd", required=True)

    # Evaluate command
    eval_p = subparsers.add_parser("evaluate", help="Evaluate reranking strategies")
    eval_p.add_argument("--linked", required=True, help="CSV with mentions and concept_candidates")
    eval_p.add_argument("--gold", required=True, help="CSV with gold concept_id labels")
    eval_p.add_argument("--notes", required=True, help="CSV with note_id and text columns")
    eval_p.add_argument("--terms", required=True, help="Parquet with concept metadata")
    eval_p.add_argument("--out", default=None, help="Output CSV for detailed results")
    eval_p.add_argument("--model", default="Qwen/Qwen3-Reranker-8B", help="Model name")
    eval_p.add_argument("--topk", type=int, default=10, help="Number of candidates to consider")
    eval_p.add_argument("--rerank-batch", type=int, default=64, help="Mentions per batch")
    eval_p.add_argument("--context-window", type=int, default=100, help="Context window size (chars)")
    eval_p.add_argument("--max-samples", type=int, default=0, help="Max samples (0=all)")
    eval_p.add_argument("--errors-only", action="store_true", help="Only evaluate error cases")
    eval_p.add_argument(
        "--strategy",
        choices=list(STRATEGIES.keys()),
        default="adaptive",
        help="Score combination strategy",
    )
    eval_p.add_argument("--alpha", type=float, default=0.7, help="Alpha for combine strategy")
    eval_p.add_argument("--confidence-threshold", type=float, default=0.95, help="Threshold for selective strategy")

    args = parser.parse_args()

    if args.cmd == "evaluate":
        run_evaluate(args)


def _prepare_row(row, note_texts, section_cache, concept_store, topk, context_window):
    """Prepare a single row for reranking. Returns data needed for scoring."""
    note_id = str(row["note_id"])
    start = int(row["start"])
    end = int(row["end"])
    mention = str(row.get("mention", ""))

    # Get bi-encoder candidates and scores
    current_cid = str(row.get("concept_id", "")) if pd.notna(row.get("concept_id")) else ""
    current_score = float(row.get("score", 0.0)) if pd.notna(row.get("score")) else 0.0

    candidate_cids = split_pipe(row.get("concept_candidates", ""))
    candidate_scores = split_pipe_float(row.get("candidate_scores", ""))

    # Build bi-encoder score dictionary
    bienc_scores: Dict[str, float] = {}
    if current_cid:
        bienc_scores[current_cid] = current_score

    for cid, score in zip(candidate_cids, candidate_scores):
        if cid and cid not in bienc_scores:
            bienc_scores[cid] = score
        if len(bienc_scores) >= topk:
            break

    cids = list(bienc_scores.keys())[:topk]

    # Get context
    note_text = note_texts.get(note_id, "")
    context = extract_context_window(note_text, start, end, context_window)
    section_spans = section_cache.get(note_id, [])
    section = get_section_for_offset(section_spans, start)

    # Build candidate descriptions
    candidates = [(cid, concept_store.get_text(cid)) for cid in cids]

    return mention, context, section, candidates, cids, bienc_scores


def run_evaluate(args):
    """Evaluate reranking strategies."""
    print("Loading data...")
    linked = pd.read_csv(args.linked, dtype={"note_id": str})
    gold = pd.read_csv(args.gold, dtype={"note_id": str, "concept_id": str})

    gold = gold.rename(columns={"concept_id": "gold_concept_id"})
    df = linked.merge(
        gold[["note_id", "start", "end", "gold_concept_id"]],
        on=["note_id", "start", "end"],
        how="inner",
    )

    if args.errors_only:
        df["concept_id"] = df["concept_id"].astype(str)
        df["gold_concept_id"] = df["gold_concept_id"].astype(str)
        df = df[df["concept_id"] != df["gold_concept_id"]].reset_index(drop=True)
        print(f"Filtered to {len(df):,} error cases")

    if args.max_samples and args.max_samples > 0 and len(df) > args.max_samples:
        df = df.sample(n=args.max_samples, random_state=42).reset_index(drop=True)
        print(f"Sampled {args.max_samples} rows for evaluation")

    print("Loading notes...")
    note_texts = load_notes_text(args.notes)
    section_cache = precompute_sections(note_texts)

    print("Loading concept store...")
    concept_store = ConceptStore(args.terms)

    print("Loading reranker model...")
    reranker = Qwen3Reranker(model_name=args.model)

    strategy_fn = STRATEGIES[args.strategy]
    strategy_kwargs = {}
    if args.strategy == "combine":
        strategy_kwargs["alpha"] = args.alpha
    elif args.strategy == "selective":
        strategy_kwargs["confidence_threshold"] = args.confidence_threshold

    print(f"\nEvaluating strategy '{args.strategy}' on {len(df):,} rows...")

    correct_before = 0
    correct_after = 0
    gold_in_topk = 0
    total = 0
    results = []

    rows_list = list(df.iterrows())

    for batch_start in tqdm(range(0, len(rows_list), args.rerank_batch), desc="Evaluating"):
        batch_rows = rows_list[batch_start:batch_start + args.rerank_batch]

        # Prepare batch data
        batch_data = []
        for idx, row in batch_rows:
            mention, context, section, candidates, cids, bienc_scores = _prepare_row(
                row, note_texts, section_cache, concept_store, args.topk, args.context_window
            )
            batch_data.append((row, mention, context, section, candidates, cids, bienc_scores))

        # Score all candidates with cross-encoder
        for row_meta, mention, context, section, candidates, cids, bienc_scores in batch_data:
            if not cids:
                continue

            total += 1
            gold_cid = str(row_meta["gold_concept_id"])

            # Check if gold is in candidates
            gold_in_cands = gold_cid in cids
            if gold_in_cands:
                gold_in_topk += 1

            # Bi-encoder top-1
            bienc_sorted = sorted(bienc_scores.items(), key=lambda x: x[1], reverse=True)
            original_top1 = bienc_sorted[0][0] if bienc_sorted else None

            if original_top1 == gold_cid:
                correct_before += 1

            # Get cross-encoder scores
            crossenc_results = reranker.score_candidates(mention, context, section, candidates)
            crossenc_scores = {cid: score for cid, score in crossenc_results}

            # Apply strategy
            combined_results = strategy_fn(bienc_scores, crossenc_scores, **strategy_kwargs)
            reranked_top1 = combined_results[0][0] if combined_results else None
            reranked_score = combined_results[0][1] if combined_results else 0.0

            if reranked_top1 == gold_cid:
                correct_after += 1

            # Find gold rank after reranking
            gold_rank_after = next(
                (i + 1 for i, (cid, _) in enumerate(combined_results) if cid == gold_cid),
                -1
            )

            results.append({
                "note_id": str(row_meta["note_id"]),
                "start": int(row_meta["start"]),
                "end": int(row_meta["end"]),
                "mention": mention,
                "gold_concept_id": gold_cid,
                "original_top1": original_top1,
                "reranked_top1": reranked_top1,
                "bienc_top1_score": bienc_scores.get(original_top1, 0.0) if original_top1 else 0.0,
                "crossenc_top1_score": crossenc_scores.get(reranked_top1, 0.0) if reranked_top1 else 0.0,
                "combined_score": reranked_score,
                "correct_before": original_top1 == gold_cid,
                "correct_after": reranked_top1 == gold_cid,
                "gold_in_topk": gold_in_cands,
                "gold_rank_after": gold_rank_after,
                "section": section,
            })

    # Print metrics
    print("\n" + "=" * 60)
    print(f"EVALUATION RESULTS - Strategy: {args.strategy}")
    print("=" * 60)
    print(f"Total samples:                    {total:,}")
    print(f"Gold in top-{args.topk}:                   {gold_in_topk:,} ({100*gold_in_topk/total:.2f}%)")
    print(f"Accuracy BEFORE (bi-encoder):     {correct_before:,} ({100*correct_before/total:.2f}%)")
    print(f"Accuracy AFTER (strategy):        {correct_after:,} ({100*correct_after/total:.2f}%)")
    print(f"Improvement:                      {correct_after - correct_before:+,} ({100*(correct_after-correct_before)/total:+.2f}%)")
    print("=" * 60)

    # Breakdown analysis
    helped = sum(1 for r in results if not r["correct_before"] and r["correct_after"])
    hurt = sum(1 for r in results if r["correct_before"] and not r["correct_after"])
    kept_correct = sum(1 for r in results if r["correct_before"] and r["correct_after"])
    kept_wrong = sum(1 for r in results if not r["correct_before"] and not r["correct_after"])

    print(f"\nBreakdown:")
    print(f"  Helped (wrong→correct):         {helped:,}")
    print(f"  Hurt (correct→wrong):           {hurt:,}")
    print(f"  Kept correct:                   {kept_correct:,}")
    print(f"  Kept wrong:                     {kept_wrong:,}")

    if args.out:
        results_df = pd.DataFrame(results)
        results_df.to_csv(args.out, index=False)
        print(f"\nDetailed results saved to: {args.out}")


if __name__ == "__main__":
    main()
