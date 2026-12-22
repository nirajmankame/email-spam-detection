"""Text preprocessing and TF-IDF vectorizer built with Python, NumPy, and Pandas."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List

import numpy as np

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "while", "with", "at", "by", "for",
    "from", "into", "of", "on", "to", "in", "out", "up", "down", "over", "under",
    "is", "am", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "will", "would", "shall", "should", "can", "could", "may",
    "might", "must", "this", "that", "these", "those", "it", "its", "i", "me", "my",
    "we", "our", "you", "your", "he", "him", "his", "she", "her", "they", "them",
    "their", "as", "so", "than", "too", "very", "just", "about", "also", "here",
    "there", "when", "where", "why", "how", "all", "any", "both", "each", "more",
    "most", "other", "some", "such", "no", "not", "only", "own", "same", "then",
}

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> List[str]:
    """Lowercase, strip punctuation, tokenize, and remove stopwords."""
    if not isinstance(text, str):
        return []
    tokens = TOKEN_PATTERN.findall(text.lower())
    return [tok for tok in tokens if tok not in STOPWORDS and len(tok) > 1]


class TfidfVectorizer:
    """Minimal TF-IDF vectorizer using smoothed IDF and L2 normalization."""

    def __init__(self, vocabulary: Dict[str, int] | None = None, idf: np.ndarray | None = None):
        self.vocabulary: Dict[str, int] = vocabulary or {}
        self.idf: np.ndarray | None = idf

    def fit(self, documents: List[str]) -> "TfidfVectorizer":
        n_docs = len(documents)
        doc_freq: Counter[str] = Counter()
        for doc in documents:
            unique_tokens = set(tokenize(doc))
            for tok in unique_tokens:
                doc_freq[tok] += 1

        sorted_terms = sorted(doc_freq.keys())
        self.vocabulary = {term: idx for idx, term in enumerate(sorted_terms)}
        self.idf = np.array(
            [math.log((1 + n_docs) / (1 + doc_freq[term])) + 1.0 for term in sorted_terms],
            dtype=float,
        )
        return self

    def transform(self, documents: List[str]) -> np.ndarray:
        if self.idf is None or not self.vocabulary:
            raise ValueError("TfidfVectorizer must be fitted before calling transform().")

        matrix = np.zeros((len(documents), len(self.vocabulary)), dtype=float)
        for row_idx, doc in enumerate(documents):
            tokens = tokenize(doc)
            if not tokens:
                continue
            counts = Counter(tokens)
            for term, count in counts.items():
                col_idx = self.vocabulary.get(term)
                if col_idx is not None:
                    tf = count / len(tokens)
                    matrix[row_idx, col_idx] = tf * self.idf[col_idx]

            norm = np.linalg.norm(matrix[row_idx])
            if norm > 0:
                matrix[row_idx] /= norm
        return matrix

    def fit_transform(self, documents: List[str]) -> np.ndarray:
        return self.fit(documents).transform(documents)

    def to_dict(self) -> dict:
        return {
            "vocabulary": self.vocabulary,
            "idf": self.idf.tolist() if self.idf is not None else [],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "TfidfVectorizer":
        return cls(
            vocabulary=data["vocabulary"],
            idf=np.array(data["idf"], dtype=float),
        )
