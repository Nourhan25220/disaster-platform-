"""Keyword search: TF-IDF weighting + cosine similarity (scikit-learn)."""
from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .preprocessing import preprocess


class KeywordIndex:
    def __init__(self, ids: list[str], texts: list[str]):
        self.ids = ids
        self.vectorizer = TfidfVectorizer(preprocessor=None, tokenizer=str.split, token_pattern=None, lowercase=False)
        self.matrix = self.vectorizer.fit_transform([preprocess(t) for t in texts])

    @property
    def vocabulary_size(self) -> int:
        return len(self.vectorizer.vocabulary_)

    def scores(self, query: str) -> np.ndarray:
        """Cosine similarity of the query against every indexed text (aligned with self.ids)."""
        q = preprocess(query)
        if not q.strip():
            return np.zeros(len(self.ids))
        return cosine_similarity(self.vectorizer.transform([q]), self.matrix).ravel()

    def search(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        s = self.scores(query)
        order = np.argsort(-s, kind="stable")[:k]
        return [(self.ids[i], float(s[i])) for i in order if s[i] > 0]
