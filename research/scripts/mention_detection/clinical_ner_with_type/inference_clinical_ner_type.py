"""
Inference + NOTE-LEVEL evaluation for Bio_ClinicalBERT + CRF
(Most correct with sliding-window inference + de-overlap + nervaluate)

Key points:
- Build windows with stride overlap
- De-overlap by dropping the first `stride` tokens of each subsequent window
- Concatenate into ONE BIO sequence per note (so entities aren’t double-counted)
- Evaluate with nervaluate loader="list"
- Works across nervaluate versions where evaluate() returns dict/tuple and where
  metrics are dicts or EvaluationResult objects
- Saves JSON safely (EvaluationResult is not JSON serializable by default)
"""

import os
import json
import torch
import pandas as pd
from tqdm import tqdm
from typing import List, Dict, Tuple, Any
from collections import defaultdict
from transformers import AutoTokenizer, AutoModel
from torchcrf import CRF
from nervaluate.evaluator import Evaluator  
import warnings
warnings.filterwarnings("ignore")
from sklearn.metrics import confusion_matrix
import numpy as np


# =========================
# CONFIG
# =========================

class Config:
    MODEL_DIR = "research/models/clinical_ner_type"
    TEST_NOTES = "research/data/mimic-iv_notes_training_set.csv"
    TEST_ANNOTATIONS = "research/data/train_annotations_with_types.csv"
    OUTPUT_DIR = "research/results/clinical_ner_evaluation"
    MAX_LEN = 512
    STRIDE = 128
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================
# MODEL
# =========================

class BertCRF(torch.nn.Module):
    def __init__(self, model_name: str, num_labels: int):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.dropout = torch.nn.Dropout(0.1)
        self.classifier = torch.nn.Linear(self.bert.config.hidden_size, num_labels)
        self.crf = CRF(num_labels, batch_first=True)

    @torch.no_grad()
    def predict(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> List[List[int]]:
        mask = attention_mask.bool()
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        emissions = self.classifier(self.dropout(outputs.last_hidden_state))
        return self.crf.decode(emissions, mask=mask)


# =========================
# JSON-SAFE CONVERSION
# =========================

def to_jsonable(obj: Any) -> Any:
    """
    Recursively convert nervaluate outputs (including EvaluationResult objects)
    into JSON-serializable Python types.
    """
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj

    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(x) for x in obj]

    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}

    # nervaluate EvaluationResult or similar objects
    if hasattr(obj, "to_dict") and callable(getattr(obj, "to_dict")):
        return to_jsonable(obj.to_dict())

    if hasattr(obj, "__dict__"):
        return to_jsonable(vars(obj))

    return str(obj)


def metric_block(x: Any) -> Dict[str, Any]:
    """
    Normalize one metric block (strict/exact/partial/ent_type) into a dict.
    Works whether x is already a dict or an EvaluationResult-like object.
    """
    if isinstance(x, dict):
        return x
    if hasattr(x, "to_dict") and callable(getattr(x, "to_dict")):
        d = x.to_dict()
        return d if isinstance(d, dict) else {}
    if hasattr(x, "__dict__"):
        d = vars(x)
        return d if isinstance(d, dict) else {}
    return {}


def f1_from_block(d: Dict[str, Any]) -> float:
    for key in ("f1", "f1_score", "f1-score"):
        if key in d and d[key] is not None:
            return float(d[key])
    return float("nan")


# =========================
# BIO ALIGNMENT (CHAR SPANS -> TOKEN OFFSETS)
# =========================

def align_labels_with_tokens(entities: List[Dict], offsets: List[Tuple[int, int]]) -> List[str]:
    labels = ["O"] * len(offsets)
    for ent in entities:
        first = True
        ent_start = int(ent["start"])
        ent_end = int(ent["end"])
        ent_type = str(ent["type"])

        for i, (s, e) in enumerate(offsets):
            if s == e:  # special/pad
                continue
            if s < ent_end and e > ent_start:  # overlap
                labels[i] = f"{'B' if first else 'I'}-{ent_type}"
                first = False
    return labels


def repair_bio(labels: List[str]) -> List[str]:
    repaired = []
    prev = "O"
    for l in labels:
        if l == "O":
            repaired.append(l)
            prev = l
            continue
        pref, typ = l.split("-", 1)
        if pref == "B":
            repaired.append(l)
        else:  # I
            if prev == "O" or prev.split("-", 1)[-1] != typ:
                repaired.append(f"B-{typ}")
            else:
                repaired.append(l)
        prev = repaired[-1]
    return repaired


# =========================
# DATA LOADERS
# =========================

def load_test_note_ids(model_dir: str) -> List[str]:
    with open(os.path.join(model_dir, "splits", "test_note_ids.txt")) as f:
        return [l.strip() for l in f if l.strip()]


def load_notes(path: str, note_ids: List[str]) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["note_id"] = df["note_id"].astype(str)
    df = df[df["note_id"].isin(note_ids)].copy()

    order = {nid: i for i, nid in enumerate(note_ids)}
    df["_o"] = df["note_id"].map(order)
    return df.sort_values("_o").drop("_o", axis=1).reset_index(drop=True)


def load_annotations(path: str, note_ids: List[str]) -> Dict[str, List[Dict]]:
    df = pd.read_csv(path)
    df["note_id"] = df["note_id"].astype(str)
    df = df.dropna(subset=["graph_type"])

    out = defaultdict(list)
    for _, r in df.iterrows():
        nid = r["note_id"]
        if nid in note_ids:
            out[nid].append(
                {"start": int(r["start"]), "end": int(r["end"]), "type": str(r["graph_type"])}
            )
    return out


# =========================
# WINDOW -> TOKEN LABELS
# =========================

def _window_token_labels(
    model: BertCRF,
    tokenizer: AutoTokenizer,
    window_input_ids: List[int],
    window_attention_mask: List[int],
    window_offsets: List[Tuple[int, int]],
    entities: List[Dict],
    id2label: Dict[int, str],
    device: torch.device,
) -> Tuple[List[str], List[str]]:
    input_ids = torch.tensor([window_input_ids], device=device)
    mask = torch.tensor([window_attention_mask], device=device)
    tokens = tokenizer.convert_ids_to_tokens(window_input_ids)

    pred_ids = model.predict(input_ids, mask)[0]

    # expand decode back to full window length at positions where mask==1
    pred_full = ["O"] * len(tokens)
    k = 0
    for j, m in enumerate(mask[0].tolist()):
        if m == 1:
            if k < len(pred_ids):
                pred_full[j] = id2label[int(pred_ids[k])]
            k += 1

    true_full = repair_bio(align_labels_with_tokens(entities, window_offsets))

    # remove [CLS]/[SEP]/[PAD] + masked tokens
    t_seq, p_seq = [], []
    for tok, t, p, m in zip(tokens, true_full, pred_full, mask[0]):
        if m.item() == 0:
            continue
        if tok.startswith("["):
            continue
        t_seq.append(t)
        p_seq.append(p)

    if len(t_seq) != len(p_seq):
        raise ValueError(f"Window length mismatch: true={len(t_seq)} pred={len(p_seq)}")

    return t_seq, p_seq


# =========================
# NOTE-LEVEL DE-OVERLAP
# =========================

def build_note_sequence_deoverlap(
    model: BertCRF,
    tokenizer: AutoTokenizer,
    text: str,
    entities: List[Dict],
    id2label: Dict[int, str],
    device: torch.device,
    max_len: int,
    stride: int,
) -> Tuple[List[str], List[str]]:
    enc = tokenizer(
        text,
        max_length=max_len,
        stride=stride,
        truncation=True,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
    )

    note_true: List[str] = []
    note_pred: List[str] = []

    for i in range(len(enc["input_ids"])):
        t_win, p_win = _window_token_labels(
            model=model,
            tokenizer=tokenizer,
            window_input_ids=enc["input_ids"][i],
            window_attention_mask=enc["attention_mask"][i],
            window_offsets=enc["offset_mapping"][i],
            entities=entities,
            id2label=id2label,
            device=device,
        )

        if i > 0:
            # de-overlap: drop the first `stride` tokens from later windows
            drop = min(stride, len(t_win))
            t_win = t_win[drop:]
            p_win = p_win[drop:]

        note_true.extend(t_win)
        note_pred.extend(p_win)

    if len(note_true) != len(note_pred):
        raise ValueError(f"Note length mismatch: true={len(note_true)} pred={len(note_pred)}")

    return note_true, note_pred


# =========================
# NERVALUATE 
# =========================

def normalize_nervaluate_output(out: Any) -> Dict[str, Any]:
    """
    Normalize Evaluator.evaluate() output across nervaluate versions.
    """
    # Newer versions: dict
    if isinstance(out, dict):
        # If it already has these fields, keep them
        if "results" in out and "results_by_tag" in out:
            return out
        # Otherwise treat it as results only
        return {
            "results": out,
            "results_by_tag": out.get("results_by_tag", {}),
            "result_indices": out.get("result_indices"),
            "result_indices_by_tag": out.get("result_indices_by_tag"),
        }

    # Older versions: tuples
    if isinstance(out, tuple) and len(out) == 4:
        results, results_by_tag, result_indices, result_indices_by_tag = out
        return {
            "results": results,
            "results_by_tag": results_by_tag,
            "result_indices": result_indices,
            "result_indices_by_tag": result_indices_by_tag,
        }

    if isinstance(out, tuple) and len(out) == 2:
        results, results_by_tag = out
        return {
            "results": results,
            "results_by_tag": results_by_tag,
            "result_indices": None,
            "result_indices_by_tag": None,
        }

    raise RuntimeError(f"Unexpected Evaluator.evaluate() return format: {type(out)}")


def evaluate_with_nervaluate(
    note_true_seqs: List[List[str]],
    note_pred_seqs: List[List[str]],
    entity_types: List[str],
) -> Dict[str, Any]:
    evaluator = Evaluator(note_true_seqs, note_pred_seqs, tags=entity_types, loader="list")

    # Report output (recommended by docs)
    print("\n" + "=" * 80)
    print("NERVALUATE SUMMARY (ALL SCENARIOS)")
    print("=" * 80)
    print(evaluator.summary_report())

    print("\n" + "=" * 80)
    print("NERVALUATE SUMMARY (PER-ENTITY, STRICT)")
    print("=" * 80)
    print(evaluator.summary_report(mode="entities"))

    normalized = normalize_nervaluate_output(evaluator.evaluate())
    results = normalized.get("results", {})
    results_by_tag = normalized.get("results_by_tag", {})

    # Print overall metrics robustly
    print("\n" + "=" * 80)
    print("OVERALL (STRICT/EXACT/PARTIAL/ENT_TYPE)")
    print("=" * 80)
    for k in ["strict", "exact", "partial", "ent_type"]:
        if k not in results:
            continue
        r = metric_block(results[k])
        if not r:
            continue
        print(f"\n{k.upper()}")
        print(f"Precision: {float(r['precision']):.2%}")
        print(f"Recall:    {float(r['recall']):.2%}")
        print(f"F1:        {f1_from_block(r):.2%}")

    # Per-type strict if available
    if isinstance(results_by_tag, dict) and results_by_tag:
        print("\n" + "=" * 80)
        print("PER-TYPE (STRICT)")
        print("=" * 80)
        for t in entity_types:
            if t in results_by_tag and "strict" in results_by_tag[t]:
                r = metric_block(results_by_tag[t]["strict"])
                if not r:
                    continue
                print(f"{t:25s}  P={float(r['precision']):.2%}  R={float(r['recall']):.2%}  F1={f1_from_block(r):.2%}")

    return normalized

def save_confusion_matrix(
    all_true: List[List[str]],
    all_pred: List[List[str]],
    out_dir: str,
):
    # Flatten token sequences
    y_true = [lab for seq in all_true for lab in seq]
    y_pred = [lab for seq in all_pred for lab in seq]

    labels = sorted(set(y_true) | set(y_pred))

    cm = confusion_matrix(y_true, y_pred, labels=labels)

    # Save as JSON
    cm_json = {
        "labels": labels,
        "matrix": cm.tolist(),
    }

    with open(os.path.join(out_dir, "confusion_matrix.json"), "w") as f:
        json.dump(cm_json, f, indent=2)

    # Also save a readable CSV
    df = pd.DataFrame(cm, index=labels, columns=labels)
    df.to_csv(os.path.join(out_dir, "confusion_matrix.csv"))

    print("\nSaved confusion matrix:")
    print(f"  - confusion_matrix.json")
    print(f"  - confusion_matrix.csv")



# =========================
# MAIN
# =========================

def main():
    cfg = Config()
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)

    with open(os.path.join(cfg.MODEL_DIR, "config.json")) as f:
        cfg_model = json.load(f)

    label2id = cfg_model["label2id"]
    id2label = {int(k): v for k, v in cfg_model["id2label"].items()}
    model_name = cfg_model["model_name"]

    entity_types = sorted({lab.split("-", 1)[1] for lab in label2id.keys() if lab != "O"})

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = BertCRF(model_name, num_labels=len(label2id))

    ckpt_path = os.path.join(cfg.MODEL_DIR, "best_model.pt")
    ckpt = torch.load(ckpt_path, map_location=cfg.DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(cfg.DEVICE).eval()

    note_ids = load_test_note_ids(cfg.MODEL_DIR)
    notes = load_notes(cfg.TEST_NOTES, note_ids)
    anns = load_annotations(cfg.TEST_ANNOTATIONS, note_ids)

    all_true: List[List[str]] = []
    all_pred: List[List[str]] = []

    print("\nBuilding NOTE-LEVEL de-overlapped BIO sequences...")
    for _, row in tqdm(notes.iterrows(), total=len(notes)):
        nid = str(row["note_id"])
        t_note, p_note = build_note_sequence_deoverlap(
            model=model,
            tokenizer=tokenizer,
            text=row["text"],
            entities=anns.get(nid, []),
            id2label=id2label,
            device=cfg.DEVICE,
            max_len=cfg.MAX_LEN,
            stride=cfg.STRIDE,
        )
        if t_note:
            all_true.append(t_note)
            all_pred.append(p_note)

    results = evaluate_with_nervaluate(all_true, all_pred, entity_types)

    save_confusion_matrix(
    all_true=all_true,
    all_pred=all_pred,
    out_dir=cfg.OUTPUT_DIR,
)

    out_path = os.path.join(cfg.OUTPUT_DIR, "results.json")
    with open(out_path, "w") as f:
        json.dump(to_jsonable(results), f, indent=2)

    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
#python research/scripts/mention_detection/clinical_ner_with_type/inference_clinical_ner_type.py