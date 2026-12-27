"""Lightweight local retrieval engine using Scikit-learn TF-IDF + cosine similarity.

Optimized for 8 GB RAM laptops: zero GPU, zero heavy embedding downloads,
fast indexing, and transparent similarity scores for every retrieved passage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from core.pdf_processor import Chunk


@dataclass
class RetrievalResult:
    """A single retrieved passage with its similarity score and rank."""

    rank: int
    score: float
    chunk: Chunk


def _normalize_query(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


class TFIDFRetriever:
    """Page-aware TF-IDF retriever with cosine similarity scoring."""

    def __init__(
        self,
        chunks: Sequence[Chunk] = (),
        ngram_range: tuple[int, int] = (1, 2),
        max_features: int = 25000,
    ) -> None:
        self.chunks: List[Chunk] = list(chunks)
        self.ngram_range = ngram_range
        self.max_features = max_features
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.matrix = None
        if self.chunks:
            self._build_index()

    def _build_index(self) -> None:
        texts = [c.text for c in self.chunks]
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=self.ngram_range,
            max_features=self.max_features,
            sublinear_tf=True,
            strip_accents="unicode",
            token_pattern=r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9\-_/.]+\b",
        )
        try:
            self.matrix = self.vectorizer.fit_transform(texts)
        except ValueError:
            # Edge case: all chunks contain only stopwords or symbols
            self.vectorizer = TfidfVectorizer(lowercase=True, token_pattern=r"(?u)\b\w+\b")
            try:
                self.matrix = self.vectorizer.fit_transform(texts)
            except ValueError:
                self.vectorizer = None
                self.matrix = None

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        min_score: float = 0.08,
    ) -> List[RetrievalResult]:
        """Return the top_k most relevant chunks scoring >= min_score.

        Returns an empty list if there is no index, the query is blank,
        or no passage clears the relevance threshold.
        """
        cleaned_query = _normalize_query(query)
        if not cleaned_query or not self.chunks or self.vectorizer is None or self.matrix is None:
            return []

        try:
            query_vec = self.vectorizer.transform([cleaned_query])
            scores = cosine_similarity(query_vec, self.matrix).flatten()
        except Exception:
            return []

        if scores.size == 0 or not np.isfinite(scores).any():
            return []

        ranked_indices = np.argsort(scores)[::-1]
        results: List[RetrievalResult] = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score < min_score:
                break
            results.append(
                RetrievalResult(
                    rank=len(results) + 1,
                    score=round(score, 4),
                    chunk=self.chunks[int(idx)],
                )
            )
            if len(results) >= max(1, int(top_k)):
                break

        return results

    def get_index_stats(self) -> dict:
        vocab_size = len(self.vectorizer.vocabulary_) if self.vectorizer and hasattr(self.vectorizer, "vocabulary_") else 0
        return {
            "num_chunks": len(self.chunks),
            "vocab_size": vocab_size,
            "ngram_range": list(self.ngram_range),
            "indexed": self.matrix is not None,
        }
