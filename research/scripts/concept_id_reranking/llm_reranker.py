#!/usr/bin/env python3
"""
LLM-based Concept Reranker using Qwen2.5-32B (4-bit quantized)

Takes candidate SNOMED concepts from a retrieval step and uses an LLM
to select the best matching concept for each mention.

Inputs:
- linked CSV: note_id,start,end,mention,concept_candidates
- terms parquet: concept_id,term
- (optional) gold CSV for evaluation: note_id,start,end,concept_id

Outputs:
- CSV with reranked concept_id predictions
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


# ============================================================================
# Utilities
# ============================================================================

def safe_int(x, default=0) -> int:
    try:
        return int(x)
    except Exception:
        return default


def split_pipe(s: Optional[str]) -> List[str]:
    if s is None or (isinstance(s, float) and math.isnan(s)):
        return []
    s = str(s)
    return s.split("|") if s else []


def clamp_str(s: Optional[str], max_len: int = 2000) -> str:
    if s is None or (isinstance(s, float) and math.isnan(s)):
        return ""
    s = str(s)
    return s[:max_len] if len(s) > max_len else s


# ============================================================================
# Concept Store
# ============================================================================

class ConceptStore:
    """Maps concept_id to text representation."""

    def __init__(self, parquet_path: str):
        df = pd.read_parquet(parquet_path)
        for c in ("concept_id", "term"):
            if c not in df.columns:
                raise ValueError(f"terms parquet missing required column: {c}")

        df["concept_id"] = df["concept_id"].astype(str)
        df["term"] = df["term"].astype(str)

        # Group all terms by concept_id
        self.concept_terms: Dict[str, List[str]] = {}
        for cid, g in df.groupby("concept_id"):
            terms = list(set(t.strip() for t in g["term"].tolist() if t and t.strip()))
            self.concept_terms[cid] = terms

    def get_text(self, concept_id: str, max_synonyms: int = 5) -> str:
        """Get text representation for a concept."""
        cid = str(concept_id)
        terms = self.concept_terms.get(cid, [])
        if not terms:
            return f"Concept {cid}"
        primary = terms[0]
        if len(terms) > 1:
            synonyms = ", ".join(terms[1 : max_synonyms + 1])
            return f"{primary} (also: {synonyms})"
        return primary


# ============================================================================
# LLM Model
# ============================================================================

class LLMReranker:
    """LLM-based reranker using Qwen2.5."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-32B-Instruct",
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

    def build_prompt(
        self,
        mention: str,
        candidates: List[Tuple[str, str]],  # [(concept_id, text), ...]
        context: Optional[str] = None,
    ) -> str:
        """Build the selection prompt."""

        candidate_list = "\n".join(
            f"{i+1}. [{cid}] {text}"
            for i, (cid, text) in enumerate(candidates)
        )

        context_str = f"\nContext: \"{context}\"" if context else ""

        prompt = f"""You are a medical coding expert. Given a clinical mention, select the SNOMED CT concept that best matches it.

Mention: "{mention}"{context_str}

Candidate concepts:
{candidate_list}

Instructions:
- Select the single best matching concept
- Consider synonyms and medical terminology
- Reply with ONLY the number (1-{len(candidates)}) of your choice
- If none match well, pick the closest one

Your answer (number only):"""

        return prompt

    @torch.inference_mode()
    def rerank(
        self,
        mention: str,
        candidates: List[Tuple[str, str]],
        context: Optional[str] = None,
        max_new_tokens: int = 8,
    ) -> Tuple[str, float]:
        """
        Rerank candidates and return the best concept_id.

        Returns:
            (best_concept_id, confidence)
        """
        if not candidates:
            return None, 0.0

        if len(candidates) == 1:
            return candidates[0][0], 1.0

        prompt = self.build_prompt(mention, candidates, context)

        messages = [{"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.eos_token_id,
        )

        # Decode only the new tokens
        response = self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        ).strip()

        # Parse the response to get selection number
        try:
            # Extract first number from response
            num_str = "".join(c for c in response.split()[0] if c.isdigit())
            selection = int(num_str)
            if 1 <= selection <= len(candidates):
                return candidates[selection - 1][0], 1.0
        except (ValueError, IndexError):
            pass

        # Fallback to first candidate if parsing fails
        return candidates[0][0], 0.5

    @torch.inference_mode()
    def rerank_batch(
        self,
        mentions: List[str],
        candidates_list: List[List[Tuple[str, str]]],
        contexts: Optional[List[str]] = None,
        max_new_tokens: int = 8,
    ) -> List[Tuple[str, float]]:
        """
        Rerank multiple mentions (processes sequentially for now).

        For true batching with LLMs, you'd need more complex logic
        to handle variable candidate counts.
        """
        results = []
        contexts = contexts or [None] * len(mentions)

        for mention, candidates, context in zip(mentions, candidates_list, contexts):
            result = self.rerank(mention, candidates, context, max_new_tokens)
            results.append(result)

        return results


# ============================================================================
# Main Commands
# ============================================================================

def predict_cmd(
    linked_path: str,
    terms_path: str,
    out_path: str,
    model_name: str,
    topk: int,
    load_in_4bit: bool,
    batch_size: int,
):
    """Run LLM reranking on linked predictions."""

    print("Loading data...")
    df = pd.read_csv(linked_path, dtype={"note_id": str})

    if "mention" not in df.columns:
        raise ValueError("linked file must contain 'mention' column.")
    if "concept_candidates" not in df.columns:
        raise ValueError("linked file must contain 'concept_candidates' column.")

    concept_store = ConceptStore(terms_path)
    reranker = LLMReranker(model_name=model_name, load_in_4bit=load_in_4bit)

    print(f"Processing {len(df):,} rows...")

    out_rows = []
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
                "candidates_seen": 0,
            })
            continue

        # Build candidate list with text
        candidates = [(cid, concept_store.get_text(cid)) for cid in cids]

        # Get context if available
        context = clamp_str(row.get("context"), 500) if "context" in row else None

        # Rerank
        best_cid, confidence = reranker.rerank(mention, candidates, context)

        out_rows.append({
            "note_id": note_id,
            "start": start,
            "end": end,
            "mention": mention,
            "concept_id": best_cid,
            "confidence": confidence,
            "candidates_seen": len(candidates),
        })

    # Save results
    out_df = pd.DataFrame(out_rows)
    out_df.to_csv(out_path, index=False)
    print(f"Wrote: {out_path} ({len(out_df):,} rows)")


def evaluate_cmd(
    linked_path: str,
    gold_path: str,
    terms_path: str,
    out_path: str,
    model_name: str,
    topk: int,
    load_in_4bit: bool,
    max_samples: int,
):
    """Run LLM reranking and evaluate against gold labels."""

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

    concept_store = ConceptStore(terms_path)
    reranker = LLMReranker(model_name=model_name, load_in_4bit=load_in_4bit)

    print(f"Evaluating on {len(df):,} rows...")

    correct = 0
    total = 0
    gold_in_candidates = 0
    results = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Evaluating"):
        mention = clamp_str(row.get("mention"), 256)
        gold_cid = str(row["gold_concept_id"])
        cids = split_pipe(row["concept_candidates"])[:topk]

        if not cids:
            continue

        total += 1

        # Check if gold is in candidates (retrieval recall)
        if gold_cid in cids:
            gold_in_candidates += 1

        # Build candidates
        candidates = [(cid, concept_store.get_text(cid)) for cid in cids]
        context = clamp_str(row.get("context"), 500) if "context" in row else None

        # Rerank
        pred_cid, confidence = reranker.rerank(mention, candidates, context)

        is_correct = (pred_cid == gold_cid)
        if is_correct:
            correct += 1

        results.append({
            "mention": mention,
            "gold_concept_id": gold_cid,
            "pred_concept_id": pred_cid,
            "correct": is_correct,
            "gold_in_candidates": gold_cid in cids,
            "confidence": confidence,
        })

    # Compute metrics
    accuracy = correct / total if total > 0 else 0
    retrieval_recall = gold_in_candidates / total if total > 0 else 0

    # Accuracy only when gold is in candidates
    correct_when_retrievable = sum(
        1 for r in results if r["correct"] and r["gold_in_candidates"]
    )
    retrievable_count = sum(1 for r in results if r["gold_in_candidates"])
    acc_when_retrievable = correct_when_retrievable / retrievable_count if retrievable_count > 0 else 0

    print("\n" + "=" * 50)
    print("EVALUATION RESULTS")
    print("=" * 50)
    print(f"Total samples:           {total:,}")
    print(f"Retrieval recall@{topk}:   {retrieval_recall:.4f}")
    print(f"Overall accuracy:        {accuracy:.4f}")
    print(f"Accuracy (gold in top-k): {acc_when_retrievable:.4f}")
    print("=" * 50)

    # Save detailed results
    if out_path:
        results_df = pd.DataFrame(results)
        results_df.to_csv(out_path, index=False)
        print(f"Detailed results saved to: {out_path}")


# ============================================================================
# CLI
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="LLM-based Concept Reranker")
    subparsers = parser.add_subparsers(dest="cmd", required=True)

    # Predict command
    pred = subparsers.add_parser("predict", help="Run reranking on linked predictions")
    pred.add_argument("--linked", required=True, help="CSV with mentions and concept_candidates")
    pred.add_argument("--terms", required=True, help="Parquet with concept_id and term columns")
    pred.add_argument("--out", required=True, help="Output CSV path")
    pred.add_argument("--model", default="Qwen/Qwen2.5-32B-Instruct", help="Model name")
    pred.add_argument("--topk", type=int, default=10, help="Number of candidates to consider")
    pred.add_argument("--no-4bit", action="store_true", help="Disable 4-bit quantization")
    pred.add_argument("--batch", type=int, default=1, help="Batch size (currently sequential)")

    # Evaluate command
    eval_p = subparsers.add_parser("evaluate", help="Evaluate reranking against gold labels")
    eval_p.add_argument("--linked", required=True, help="CSV with mentions and concept_candidates")
    eval_p.add_argument("--gold", required=True, help="CSV with gold concept_id labels")
    eval_p.add_argument("--terms", required=True, help="Parquet with concept_id and term columns")
    eval_p.add_argument("--out", default=None, help="Output CSV for detailed results")
    eval_p.add_argument("--model", default="Qwen/Qwen2.5-32B-Instruct", help="Model name")
    eval_p.add_argument("--topk", type=int, default=10, help="Number of candidates to consider")
    eval_p.add_argument("--no-4bit", action="store_true", help="Disable 4-bit quantization")
    eval_p.add_argument("--max-samples", type=int, default=0, help="Max samples to evaluate (0=all)")

    args = parser.parse_args()

    if args.cmd == "predict":
        predict_cmd(
            linked_path=args.linked,
            terms_path=args.terms,
            out_path=args.out,
            model_name=args.model,
            topk=args.topk,
            load_in_4bit=not args.no_4bit,
            batch_size=args.batch,
        )
    elif args.cmd == "evaluate":
        evaluate_cmd(
            linked_path=args.linked,
            gold_path=args.gold,
            terms_path=args.terms,
            out_path=args.out,
            model_name=args.model,
            topk=args.topk,
            load_in_4bit=not args.no_4bit,
            max_samples=args.max_samples,
        )


if __name__ == "__main__":
    main()


# Example usage:
#
# # Predict
# python llm_reranker.py predict \
#   --linked data/linked_mentions.csv \
#   --terms data/concepts.parquet \
#   --out results/llm_reranked.csv
#
# # Evaluate
# python llm_reranker.py evaluate \
#   --linked data/linked_mentions.csv \
#   --gold data/gold_annotations.csv \
#   --terms data/concepts.parquet \
#   --out results/eval_details.csv \
#   --max-samples 1000
