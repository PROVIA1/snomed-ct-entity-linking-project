#!/usr/bin/env python3
"""
Qwen3-Reranker-8B for SNOMED CT Entity Linking

Uses the official Qwen3-Reranker yes/no token logit scoring approach.
Loads with bitsandbytes 4-bit quantization to fit on 16GB GPUs.

For each mention, we:
1. Build a query from the mention text + clinical context
2. Score each candidate concept using yes/no token logits
3. Rerank candidates by relevance score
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
# Qwen3 Reranker via vLLM
# ---------------------------------------------------------------------------

# Prompt templates — must match the official Qwen3-Reranker format exactly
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

# Task instruction for medical entity linking
INSTRUCTION = (
    "Given a medical term from a clinical note with its surrounding context, "
    "determine if the SNOMED CT concept correctly matches the meaning of the term."
)


class Qwen3Reranker:
    """
    Qwen3-Reranker-8B using transformers with yes/no token logit scoring.

    Uses bitsandbytes 4-bit quantization to fit on 16GB GPUs.
    Supports two modes:
    - pointwise: Score each candidate independently via yes/no logits
    - listwise: Show all candidates and pick the best via generation
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-Reranker-8B",
        load_in_4bit: bool = True,
        mode: str = "pointwise",  # "pointwise" or "listwise"
    ):
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        print(f"Loading model: {model_name} (4-bit={load_in_4bit}, mode={mode})")
        self.mode = mode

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

        # Get yes/no token IDs for pointwise mode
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
        """Score a list of formatted query-document pair strings (pointwise)."""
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

    @torch.no_grad()
    def rank_listwise(
        self, mention: str, context: str, section: str, candidates: List[Tuple[str, str]]
    ) -> List[Tuple[str, float]]:
        """Rank candidates by showing all at once and asking for the best (listwise)."""
        # Build a prompt that shows all candidates
        cand_list = "\n".join(
            f"{i+1}. {desc}" for i, (_, desc) in enumerate(candidates)
        )
        prompt = (
            f"<|im_start|>system\n"
            f"You are a clinical terminology expert. Select the SNOMED CT concept that best matches "
            f"the medical term in its clinical context. Output ONLY the number (1-{len(candidates)}).<|im_end|>\n"
            f"<|im_start|>user\n"
            f"Medical term: \"{mention}\"\n"
            f"Section: {section}\n"
            f"Context: {context}\n\n"
            f"Candidate concepts:\n{cand_list}\n\n"
            f"Which concept best matches the term? Answer with just the number.<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(self.model.device)
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=5,
            do_sample=False,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        response = self.tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

        # Parse the number from response
        import re
        match = re.search(r"(\d+)", response)
        if match:
            idx = int(match.group(1)) - 1
            if 0 <= idx < len(candidates):
                # Put chosen candidate first with score 1.0, others with decreasing scores
                results = []
                for i, (cid, desc) in enumerate(candidates):
                    score = 1.0 if i == idx else 0.5 - (abs(i - idx) * 0.05)
                    results.append((cid, max(0.0, score)))
                results.sort(key=lambda x: x[1], reverse=True)
                return results

        # Fallback: return original order with uniform scores
        return [(cid, 0.5) for cid, _ in candidates]

    def rerank_batch(
        self,
        mentions: List[str],
        contexts: List[str],
        sections: List[str],
        candidates_list: List[List[Tuple[str, str]]],
    ) -> List[List[Tuple[str, float]]]:
        """Rerank candidates for multiple mentions."""
        results_list = []

        for mention, context, section, candidates in zip(
            mentions, contexts, sections, candidates_list
        ):
            if not candidates:
                results_list.append([])
                continue

            if len(candidates) == 1:
                results_list.append([(candidates[0][0], 1.0)])
                continue

            if self.mode == "listwise":
                results = self.rank_listwise(mention, context, section, candidates)
            else:
                # Pointwise scoring
                query_text = f"Medical term: '{mention}' | Section: {section} | Context: {context}"
                texts = [self._format_pair(query_text, desc) for _, desc in candidates]
                scores = self.score_pairs(texts)
                results = [(cid, score) for (cid, _), score in zip(candidates, scores)]
                results.sort(key=lambda x: x[1], reverse=True)

            results_list.append(results)

        return results_list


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
    parser = argparse.ArgumentParser(description="Qwen3-Reranker-8B for SNOMED CT (vLLM)")
    subparsers = parser.add_subparsers(dest="cmd", required=True)

    # Predict command
    pred = subparsers.add_parser("predict", help="Run reranking on linked predictions")
    pred.add_argument("--linked", required=True, help="CSV with mentions and concept_candidates")
    pred.add_argument("--notes", required=True, help="CSV with note_id and text columns")
    pred.add_argument("--terms", required=True, help="Parquet with concept metadata")
    pred.add_argument("--out", required=True, help="Output CSV path")
    pred.add_argument("--model", default="Qwen/Qwen3-Reranker-8B", help="Model name")
    pred.add_argument("--topk", type=int, default=10, help="Number of candidates to rerank")
    pred.add_argument("--rerank-batch", type=int, default=64, help="Mentions per batch")
    pred.add_argument("--context-window", type=int, default=100, help="Context window size (chars)")
    pred.add_argument("--mode", choices=["pointwise", "listwise"], default="pointwise", help="Reranking mode")

    # Evaluate command
    eval_p = subparsers.add_parser("evaluate", help="Evaluate reranking against gold labels")
    eval_p.add_argument("--linked", required=True, help="CSV with mentions and concept_candidates")
    eval_p.add_argument("--gold", required=True, help="CSV with gold concept_id labels")
    eval_p.add_argument("--notes", required=True, help="CSV with note_id and text columns")
    eval_p.add_argument("--terms", required=True, help="Parquet with concept metadata")
    eval_p.add_argument("--out", default=None, help="Output CSV for detailed results")
    eval_p.add_argument("--model", default="Qwen/Qwen3-Reranker-8B", help="Model name")
    eval_p.add_argument("--topk", type=int, default=10, help="Number of candidates to rerank")
    eval_p.add_argument("--rerank-batch", type=int, default=64, help="Mentions per batch")
    eval_p.add_argument("--context-window", type=int, default=100, help="Context window size (chars)")
    eval_p.add_argument("--max-samples", type=int, default=0, help="Max samples (0=all)")
    eval_p.add_argument("--errors-only", action="store_true", help="Only evaluate rows where current top-1 != gold")
    eval_p.add_argument("--mode", choices=["pointwise", "listwise"], default="pointwise", help="Reranking mode")

    args = parser.parse_args()

    if args.cmd == "predict":
        run_predict(args)
    elif args.cmd == "evaluate":
        run_evaluate(args)


def _prepare_row(row, note_texts, section_cache, concept_store, topk, context_window):
    """Prepare a single row for reranking. Returns (mention, context, section, candidates, cids)."""
    note_id = str(row["note_id"])
    start = int(row["start"])
    end = int(row["end"])
    mention = str(row.get("mention", ""))

    # Include the current top-1 concept_id in the candidate pool
    current_cid = str(row.get("concept_id", "")) if pd.notna(row.get("concept_id")) else ""
    candidate_cids = split_pipe(row.get("concept_candidates", ""))

    # Prepend current concept_id and deduplicate while preserving order
    raw_cids = ([current_cid] if current_cid else []) + candidate_cids
    seen = set()
    cids = []
    for cid in raw_cids:
        if cid and cid not in seen:
            seen.add(cid)
            cids.append(cid)
        if len(cids) >= topk:
            break

    note_text = note_texts.get(note_id, "")
    context = extract_context_window(note_text, start, end, context_window)
    section_spans = section_cache.get(note_id, [])
    section = get_section_for_offset(section_spans, start)

    candidates = [(cid, concept_store.get_text(cid)) for cid in cids]

    return mention, context, section, candidates, cids


def run_predict(args):
    """Run reranking on linked predictions."""
    print("Loading data...")
    df = pd.read_csv(args.linked, dtype={"note_id": str})

    print("Loading notes...")
    note_texts = load_notes_text(args.notes)
    section_cache = precompute_sections(note_texts)

    print("Loading concept store...")
    concept_store = ConceptStore(args.terms)

    print("Loading reranker model...")
    reranker = Qwen3Reranker(model_name=args.model, mode=args.mode)

    print(f"Processing {len(df):,} rows in batches of {args.rerank_batch}...")

    out_rows = []
    rows_list = list(df.iterrows())

    for batch_start in tqdm(range(0, len(rows_list), args.rerank_batch), desc="Reranking"):
        batch_rows = rows_list[batch_start:batch_start + args.rerank_batch]

        mentions, contexts, sections = [], [], []
        candidates_list = []
        batch_cids = []
        batch_meta = []

        for idx, row in batch_rows:
            mention, context, section, candidates, cids = _prepare_row(
                row, note_texts, section_cache, concept_store, args.topk, args.context_window
            )
            mentions.append(mention)
            contexts.append(context)
            sections.append(section)
            candidates_list.append(candidates)
            batch_cids.append(cids)
            batch_meta.append(row)

        # Batch rerank
        all_reranked = reranker.rerank_batch(
            mentions, contexts, sections, candidates_list
        )

        for i, (row_meta, reranked, cids) in enumerate(
            zip(batch_meta, all_reranked, batch_cids)
        ):
            best_cid, best_score = reranked[0] if reranked else (None, 0.0)
            original_rank = cids.index(best_cid) + 1 if best_cid and best_cid in cids else -1

            out_rows.append({
                "note_id": str(row_meta["note_id"]),
                "start": int(row_meta["start"]),
                "end": int(row_meta["end"]),
                "mention": str(row_meta.get("mention", "")),
                "concept_id": row_meta.get("concept_id"),
                "reranked_concept_id": best_cid,
                "reranked_score": best_score,
                "original_rank_of_reranked": original_rank,
                "section": sections[i],
            })

    out_df = pd.DataFrame(out_rows)
    out_df.to_csv(args.out, index=False)
    print(f"\nWrote: {args.out} ({len(out_df):,} rows)")


def run_evaluate(args):
    """Evaluate reranking against gold labels."""
    print("Loading data...")
    linked = pd.read_csv(args.linked, dtype={"note_id": str})
    gold = pd.read_csv(args.gold, dtype={"note_id": str, "concept_id": str})

    gold = gold.rename(columns={"concept_id": "gold_concept_id"})
    df = linked.merge(
        gold[["note_id", "start", "end", "gold_concept_id"]],
        on=["note_id", "start", "end"],
        how="inner",
    )

    # Filter to only error cases (gold != current top-1) if requested
    if args.errors_only:
        df["concept_id"] = df["concept_id"].astype(str)
        df["gold_concept_id"] = df["gold_concept_id"].astype(str)
        df = df[df["concept_id"] != df["gold_concept_id"]].reset_index(drop=True)
        print(f"Filtered to {len(df):,} error cases (gold != top-1)")

    if args.max_samples and args.max_samples > 0 and len(df) > args.max_samples:
        df = df.sample(n=args.max_samples, random_state=42).reset_index(drop=True)
        print(f"Sampled {args.max_samples} rows for evaluation")

    print("Loading notes...")
    note_texts = load_notes_text(args.notes)
    section_cache = precompute_sections(note_texts)

    print("Loading concept store...")
    concept_store = ConceptStore(args.terms)

    print("Loading reranker model...")
    reranker = Qwen3Reranker(model_name=args.model, mode=args.mode)

    print(f"Evaluating on {len(df):,} rows in batches of {args.rerank_batch}...")

    correct_before = 0
    correct_after = 0
    gold_in_topk = 0
    total = 0
    results = []

    rows_list = list(df.iterrows())

    for batch_start in tqdm(range(0, len(rows_list), args.rerank_batch), desc="Evaluating"):
        batch_rows = rows_list[batch_start:batch_start + args.rerank_batch]

        mentions, contexts, sections = [], [], []
        candidates_list = []
        batch_cids = []
        batch_meta = []

        for idx, row in batch_rows:
            mention, context, section, candidates, cids = _prepare_row(
                row, note_texts, section_cache, concept_store, args.topk, args.context_window
            )
            mentions.append(mention)
            contexts.append(context)
            sections.append(section)
            candidates_list.append(candidates)
            batch_cids.append(cids)
            batch_meta.append(row)

        # Batch rerank
        all_reranked = reranker.rerank_batch(
            mentions, contexts, sections, candidates_list
        )

        for i, (row_meta, reranked, cids) in enumerate(
            zip(batch_meta, all_reranked, batch_cids)
        ):
            if not cids:
                continue

            total += 1
            gold_cid = str(row_meta["gold_concept_id"])
            original_top1 = cids[0]

            gold_in_cands = gold_cid in cids
            if gold_in_cands:
                gold_in_topk += 1

            if original_top1 == gold_cid:
                correct_before += 1

            reranked_top1, reranked_score = reranked[0] if reranked else (None, 0.0)
            if reranked_top1 == gold_cid:
                correct_after += 1

            gold_rank_after = next(
                (j + 1 for j, (cid, _) in enumerate(reranked) if cid == gold_cid),
                -1
            )

            results.append({
                "note_id": str(row_meta["note_id"]),
                "start": int(row_meta["start"]),
                "end": int(row_meta["end"]),
                "mention": mentions[i],
                "gold_concept_id": gold_cid,
                "original_top1": original_top1,
                "reranked_top1": reranked_top1,
                "reranked_score": reranked_score,
                "correct_before": original_top1 == gold_cid,
                "correct_after": reranked_top1 == gold_cid,
                "gold_in_topk": gold_in_cands,
                "gold_rank_after": gold_rank_after,
                "section": sections[i],
            })

    # Print metrics
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"Total samples:                    {total:,}")
    print(f"Gold in top-{args.topk}:                   {gold_in_topk:,} ({100*gold_in_topk/total:.2f}%)")
    print(f"Accuracy BEFORE reranking:        {correct_before:,} ({100*correct_before/total:.2f}%)")
    print(f"Accuracy AFTER reranking:         {correct_after:,} ({100*correct_after/total:.2f}%)")
    print(f"Improvement:                      {correct_after - correct_before:+,} ({100*(correct_after-correct_before)/total:+.2f}%)")
    print("=" * 60)

    retrievable = [r for r in results if r["gold_in_topk"]]
    if retrievable:
        acc_before_retr = sum(1 for r in retrievable if r["correct_before"]) / len(retrievable)
        acc_after_retr = sum(1 for r in retrievable if r["correct_after"]) / len(retrievable)
        print(f"\nWhen gold is in top-{args.topk}:")
        print(f"  Accuracy BEFORE: {100*acc_before_retr:.2f}%")
        print(f"  Accuracy AFTER:  {100*acc_after_retr:.2f}%")

    if args.out:
        results_df = pd.DataFrame(results)
        results_df.to_csv(args.out, index=False)
        print(f"\nDetailed results saved to: {args.out}")


if __name__ == "__main__":
    main()


# Example usage:
#
# Evaluate on subset:
#   python qwen3_reranker.py evaluate \
#       --linked scratch/winners/error_analysis_stage1/span_refinement/cleaned_bl30_p30_final_linked_krissbert_v2.csv \
#       --gold research/data/test_annotations.csv \
#       --notes research/data/mimic-iv_notes_test_set.csv \
#       --terms research/data/snomedgraph/terms_with_mention_omop_indexed_output.parquet \
#       --out research/results/pred_test/qwen3_reranker_eval.csv \
#       --topk 10 --max-samples 500
#
# Full prediction:
#   python qwen3_reranker.py predict \
#       --linked scratch/winners/error_analysis_stage1/span_refinement/cleaned_bl30_p30_final_linked_krissbert_v2.csv \
#       --notes research/data/mimic-iv_notes_test_set.csv \
#       --terms research/data/snomedgraph/terms_with_mention_omop_indexed_output.parquet \
#       --out research/results/pred_test/reranked_qwen3.csv \
#       --topk 10
