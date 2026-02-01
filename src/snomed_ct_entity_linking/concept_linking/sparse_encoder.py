"""
BM25 sparse encoder for hybrid search.

Generates sparse vectors using BM25 scoring with character n-grams.
Must use the same vocabulary as the indexed Qdrant collection.
"""

import pickle
import re
from collections import Counter
from pathlib import Path

import numpy as np


class BM25SparseEncoder:
    """
    BM25-style sparse encoder using character n-grams.

    The encoder must be fitted on the same corpus used for indexing
    to ensure vocabulary alignment.

    Args:
        k1: BM25 k1 parameter (term frequency saturation)
        b: BM25 b parameter (length normalization)
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b

        self.vocab: dict[str, int] = {}
        self.idf: dict[str, float] = {}
        self.avgdl: float = 0.0
        self.num_docs: int = 0

    def _tokenize(self, text: str) -> list[str]:
        """
        Tokenize text into words + character 3-grams.

        Args:
            text: Input text

        Returns:
            List of tokens (words + 3-grams)
        """
        text = text.lower()
        tokens = []

        # Word-level tokens
        words = re.findall(r"\b\w+\b", text)
        tokens.extend(words)

        # Character 3-grams for each word
        for word in words:
            if len(word) >= 3:
                for i in range(len(word) - 2):
                    tokens.append(word[i : i + 3])

        return tokens

    def fit(self, texts: list[str]) -> None:
        """
        Build vocabulary and compute IDF from corpus.

        Args:
            texts: List of texts to fit on
        """
        from collections import defaultdict

        doc_freqs: dict[str, int] = defaultdict(int)
        total_len = 0

        for text in texts:
            tokens = self._tokenize(text)
            total_len += len(tokens)
            unique_tokens = set(tokens)
            for token in unique_tokens:
                doc_freqs[token] += 1

        self.num_docs = len(texts)
        self.avgdl = total_len / max(self.num_docs, 1)

        # Build vocab and IDF
        for idx, (token, df) in enumerate(sorted(doc_freqs.items())):
            self.vocab[token] = idx
            # IDF formula: log((N - df + 0.5) / (df + 0.5) + 1)
            self.idf[token] = np.log(
                (self.num_docs - df + 0.5) / (df + 0.5) + 1.0
            )

    def encode(self, text: str) -> tuple[list[int], list[float]]:
        """
        Encode text to sparse vector.

        Args:
            text: Text to encode

        Returns:
            Tuple of (indices, values) for sparse vector
        """
        tokens = self._tokenize(text)
        term_freqs = Counter(tokens)
        doc_len = len(tokens)

        indices = []
        values = []

        for token, tf in term_freqs.items():
            if token not in self.vocab:
                continue

            idx = self.vocab[token]
            idf = self.idf.get(token, 0.0)

            # BM25 score
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (
                1 - self.b + self.b * (doc_len / self.avgdl)
            )
            score = idf * (numerator / denominator)

            if score > 0:
                indices.append(idx)
                values.append(score)

        return indices, values

    def save(self, path: str | Path) -> None:
        """
        Save encoder state to pickle file.

        Args:
            path: Output path
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        state = {
            "k1": self.k1,
            "b": self.b,
            "vocab": self.vocab,
            "idf": self.idf,
            "avgdl": self.avgdl,
            "num_docs": self.num_docs,
        }

        with open(path, "wb") as f:
            pickle.dump(state, f)

    @classmethod
    def load(cls, path: str | Path) -> "BM25SparseEncoder":
        """
        Load encoder from pickle file.

        Args:
            path: Path to saved encoder

        Returns:
            Loaded BM25SparseEncoder
        """
        path = Path(path)

        with open(path, "rb") as f:
            state = pickle.load(f)

        encoder = cls(k1=state["k1"], b=state["b"])
        encoder.vocab = state["vocab"]
        encoder.idf = state["idf"]
        encoder.avgdl = state["avgdl"]
        encoder.num_docs = state["num_docs"]

        return encoder

    @property
    def vocab_size(self) -> int:
        """Get vocabulary size."""
        return len(self.vocab)
