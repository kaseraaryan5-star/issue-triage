"""Duplicate detection with TF-IDF cosine similarity.

Fits a vectorizer over the candidate issues plus the new one on every call. That is fine
for a few hundred issues per repo; for larger repos, cache the matrix or use embeddings.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from .classifier import issue_text


@dataclass(frozen=True)
class Candidate:
    number: int
    title: str
    body: str


@dataclass(frozen=True)
class Match:
    number: int
    title: str
    score: float


class DuplicateFinder:
    def __init__(self, threshold: float = 0.30, top_k: int = 3):
        self.threshold = threshold
        self.top_k = top_k

    def find(self, title: str, body: str | None, candidates: Sequence[Candidate]) -> list[Match]:
        if not candidates:
            return []
        texts = [issue_text(c.title, c.body) for c in candidates] + [issue_text(title, body)]
        try:
            matrix = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english").fit_transform(texts)
        except ValueError:  # empty vocabulary (e.g. the text is only stop words)
            return []
        scores = linear_kernel(matrix[-1], matrix[:-1]).ravel()
        ranked = sorted(zip(candidates, scores), key=lambda p: p[1], reverse=True)
        return [
            Match(c.number, c.title, round(float(s), 3))
            for c, s in ranked[: self.top_k]
            if s >= self.threshold
        ]
