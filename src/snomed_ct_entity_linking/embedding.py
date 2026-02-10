"""KRISSBERT embedding module for SNOMED entity linking.

This module provides functions for encoding mentions with entity markers
using the KRISSBERT model, which is designed for entity linking tasks.

Key components:
- pack_krissbert(): Pack input with entity markers [CLS] left <ENT> mention </ENT> right [SEP]
- encode_mentions(): Batch encode (left, mention, right) triples to vectors
- KrissbertEncoder: High-level wrapper for mention encoding

The KRISSBERT packing strategy:
1. Tokenize left context, mention, and right context separately
2. Build core sequence: <ENT> mention </ENT>
3. Allocate remaining budget 50/50 to left/right context
4. Reallocate unused budget from short side to long side
5. Assemble: [CLS] left_trim <ENT> mention </ENT> right_trim [SEP] [PAD]...
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from .config import load_config
from .constants import DEFAULT_BATCH_SIZE, DEFAULT_MAX_LEN, ENT_END, ENT_START
from .utils import get_device


def pack_krissbert(
    tokenizer,
    left_ctx: str,
    mention: str,
    right_ctx: str,
    max_len: int = DEFAULT_MAX_LEN,
) -> tuple[list[int], list[int]]:
    """
    Pack input as [CLS] left_ctx <ENT> mention </ENT> right_ctx [SEP].

    Tokenizes each part separately, allocates context budget half-left/half-right,
    reallocates unused budget to the other side, and pads to max_len.

    Args:
        tokenizer: HuggingFace tokenizer with <ENT> and </ENT> in vocabulary
        left_ctx: Left context text
        mention: Mention text (will be wrapped with entity markers)
        right_ctx: Right context text
        max_len: Maximum sequence length (default: 128)

    Returns:
        Tuple of (input_ids, attention_mask) as lists of ints

    Example:
        >>> ids, mask = pack_krissbert(tokenizer, "patient has", "chest pain", "and fever")
        >>> tokenizer.decode(ids)
        '[CLS] patient has <ENT> chest pain </ENT> and fever [SEP] [PAD]...'
    """
    # Tokenize each part separately (no special tokens)
    left_ids = tokenizer.encode(left_ctx, add_special_tokens=False) if left_ctx else []
    mention_ids = tokenizer.encode(mention, add_special_tokens=False) if mention else []
    right_ids = tokenizer.encode(right_ctx, add_special_tokens=False) if right_ctx else []

    # Get marker token IDs
    ent_s = tokenizer.convert_tokens_to_ids(ENT_START)
    ent_e = tokenizer.convert_tokens_to_ids(ENT_END)

    # Build core: <ENT> mention </ENT>
    core = [ent_s] + mention_ids + [ent_e]

    # Reserve space for [CLS] and [SEP]
    max_ctx = max_len - len(core) - 2

    if max_ctx < 0:
        # Mention itself is too long; hard-truncate mention tokens but keep markers
        keep = max_len - 2 - 2  # space for markers + CLS/SEP
        core = [ent_s] + mention_ids[: max(0, keep)] + [ent_e]
        max_ctx = 0

    # Start with half/half budget
    left_budget = max_ctx // 2
    right_budget = max_ctx - left_budget

    # Reallocate unused budget from short side to long side
    left_actual = min(len(left_ids), left_budget)
    right_actual = min(len(right_ids), right_budget)

    left_unused = left_budget - left_actual
    right_unused = right_budget - right_actual

    # Give unused budget to the other side
    if left_unused > 0 and len(right_ids) > right_budget:
        # Left is short, give extra to right
        right_budget += left_unused
    if right_unused > 0 and len(left_ids) > left_budget:
        # Right is short, give extra to left
        left_budget += right_unused

    # Trim context (left: keep end, right: keep beginning)
    left_trim = left_ids[-left_budget:] if left_budget > 0 else []
    right_trim = right_ids[:right_budget] if right_budget > 0 else []

    # Assemble final sequence: [CLS] left_ctx <ENT> mention </ENT> right_ctx [SEP]
    ids = [tokenizer.cls_token_id] + left_trim + core + right_trim + [tokenizer.sep_token_id]
    attn = [1] * len(ids)

    # Pad to max_len
    pad_len = max_len - len(ids)
    if pad_len > 0:
        ids += [tokenizer.pad_token_id] * pad_len
        attn += [0] * pad_len

    # Sanity check: prevent silent bugs from length mismatches
    assert len(ids) == max_len and len(attn) == max_len, (
        f"Length mismatch: ids={len(ids)}, attn={len(attn)}, expected={max_len}"
    )

    return ids, attn


def pack_krissbert_no_context(
    tokenizer,
    mention: str,
    max_len: int = DEFAULT_MAX_LEN,
) -> tuple[list[int], list[int]]:
    """
    Pack a mention without context (for dictionary-style entries).

    Format: [CLS] <ENT> mention </ENT> [SEP] [PAD]...

    Args:
        tokenizer: HuggingFace tokenizer
        mention: Mention text
        max_len: Maximum sequence length

    Returns:
        Tuple of (input_ids, attention_mask)
    """
    return pack_krissbert(tokenizer, "", mention, "", max_len)


@torch.inference_mode()
def encode_mentions(
    tokenizer,
    model,
    triples: list[tuple[str, str, str]],
    device: str = "auto",
    max_len: int = DEFAULT_MAX_LEN,
    batch_size: int = DEFAULT_BATCH_SIZE,
    show_progress: bool = False,
) -> np.ndarray:
    """
    Encode (left_ctx, mention, right_ctx) triples with entity markers.

    Uses KRISSBERT packing to encode mentions with surrounding context,
    applies CLS pooling, and L2 normalizes the output vectors.

    Args:
        tokenizer: HuggingFace tokenizer
        model: HuggingFace model (e.g., KRISSBERT)
        triples: List of (left_context, mention, right_context) tuples
        device: Device to use ('cuda', 'cpu', 'mps', or 'auto')
        max_len: Maximum sequence length
        batch_size: Batch size for encoding
        show_progress: Whether to show progress bar

    Returns:
        np.ndarray of shape (len(triples), hidden_size) with L2-normalized vectors

    Example:
        >>> triples = [("patient has", "chest pain", "and fever")]
        >>> vectors = encode_mentions(tokenizer, model, triples)
        >>> vectors.shape
        (1, 768)
    """
    if device == "auto":
        device = get_device()

    all_vecs = []
    use_fp16 = device == "cuda"

    iterator = range(0, len(triples), batch_size)
    if show_progress:
        iterator = tqdm(iterator, desc="Encoding (KRISSBERT)")

    for i in iterator:
        batch_triples = triples[i : i + batch_size]

        packed = [
            pack_krissbert(tokenizer, left, mention, right, max_len)
            for left, mention, right in batch_triples
        ]
        ids_list, attn_list = zip(*packed, strict=True)

        # Convert to tensors
        input_ids = torch.tensor(ids_list, dtype=torch.long, device=device)
        attention_mask = torch.tensor(attn_list, dtype=torch.long, device=device)

        # Forward pass with optional fp16
        with torch.autocast(device_type="cuda", enabled=use_fp16):
            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=torch.zeros_like(input_ids),
            )

        # CLS pooling + normalization
        cls = out.last_hidden_state[:, 0, :].float()
        cls = F.normalize(cls, p=2, dim=1)

        all_vecs.append(cls.cpu().numpy().astype(np.float32))

    return np.vstack(all_vecs)


class KrissbertEncoder:
    """
    High-level KRISSBERT encoder wrapper for mention encoding.

    Handles model loading, entity marker verification, and provides
    a simple interface for encoding mention triples.

    Attributes:
        tokenizer: Loaded HuggingFace tokenizer
        model: Loaded HuggingFace model
        device: Device being used
        max_len: Maximum sequence length

    Example:
        >>> encoder = KrissbertEncoder()
        >>> triples = [("patient has", "chest pain", "and fever")]
        >>> vectors = encoder.encode(triples)
        >>> vectors.shape
        (1, 768)
    """

    def __init__(
        self,
        model_path: str | None = None,
        device: str = "auto",
        max_len: int = DEFAULT_MAX_LEN,
    ):
        """
        Initialize the KRISSBERT encoder.

        Args:
            model_path: HuggingFace model path or ID. Falls back to config if None.
            device: Device to use ('cuda', 'cpu', 'mps', or 'auto')
            max_len: Maximum sequence length for encoding
        """
        if model_path is None:
            config = load_config()
            model_path = config.models.krissbert

        if device == "auto":
            device = get_device()

        self.device = device
        self.max_len = max_len
        self.model_path = model_path

        # Load tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModel.from_pretrained(model_path).to(device).eval()

        # Verify/add entity markers
        self._ensure_entity_markers()

    def _ensure_entity_markers(self) -> None:
        """Ensure entity markers are in the tokenizer vocabulary."""
        ent_s_id = self.tokenizer.convert_tokens_to_ids(ENT_START)
        ent_e_id = self.tokenizer.convert_tokens_to_ids(ENT_END)

        if ent_s_id == self.tokenizer.unk_token_id or ent_e_id == self.tokenizer.unk_token_id:
            # Add special tokens and resize embeddings
            self.tokenizer.add_special_tokens({"additional_special_tokens": [ENT_START, ENT_END]})
            self.model.resize_token_embeddings(len(self.tokenizer))

    def encode(
        self,
        triples: list[tuple[str, str, str]],
        batch_size: int = DEFAULT_BATCH_SIZE,
        show_progress: bool = False,
    ) -> np.ndarray:
        """
        Encode mention triples to normalized vectors.

        Args:
            triples: List of (left_context, mention, right_context) tuples
            batch_size: Batch size for encoding
            show_progress: Whether to show progress bar

        Returns:
            np.ndarray of shape (len(triples), hidden_size) with L2-normalized vectors
        """
        return encode_mentions(
            self.tokenizer,
            self.model,
            triples,
            device=self.device,
            max_len=self.max_len,
            batch_size=batch_size,
            show_progress=show_progress,
        )

    def encode_terms(
        self,
        terms: list[str],
        batch_size: int = DEFAULT_BATCH_SIZE,
        show_progress: bool = False,
    ) -> np.ndarray:
        """
        Encode terms without context (dictionary-style).

        Args:
            terms: List of term strings
            batch_size: Batch size for encoding
            show_progress: Whether to show progress bar

        Returns:
            np.ndarray of shape (len(terms), hidden_size) with L2-normalized vectors
        """
        triples = [("", term, "") for term in terms]
        return self.encode(triples, batch_size=batch_size, show_progress=show_progress)

    @property
    def hidden_size(self) -> int:
        """Return the model's hidden dimension size."""
        return self.model.config.hidden_size
