"""Corpus statistics for the Analytics page."""
from __future__ import annotations

from collections import Counter

import pandas as pd

from .document_loader import Document
from .preprocessing import tokenize


def doc_table(docs: list[Document]) -> pd.DataFrame:
    rows = []
    for d in docs:
        raw = tokenize(d.text, stem_words=False, remove_stopwords=False)
        proc = tokenize(d.text)
        rows.append({"ID": d.doc_id, "Title": d.title, "Category": d.category, "File": d.filename,
                     "Sections": len(d.sections), "Words": len(raw), "Terms after preprocessing": len(proc),
                     "Unique terms": len(set(proc))})
    return pd.DataFrame(rows)


def vocabulary_stats(docs: list[Document]) -> dict:
    raw_tokens = [t for d in docs for t in tokenize(d.text, stem_words=False, remove_stopwords=False)]
    nostop = [t for d in docs for t in tokenize(d.text, stem_words=False)]
    stemmed = [t for d in docs for t in tokenize(d.text)]
    return {
        "documents": len(docs),
        "total_tokens": len(raw_tokens),
        "vocabulary_raw": len(set(raw_tokens)),
        "vocabulary_no_stopwords": len(set(nostop)),
        "vocabulary_stemmed": len(set(stemmed)),
        "avg_doc_length": len(raw_tokens) / max(1, len(docs)),
        "term_freq": Counter(stemmed),
    }


def top_terms_df(stats: dict, n: int = 25) -> pd.DataFrame:
    return pd.DataFrame(stats["term_freq"].most_common(n), columns=["Term (stemmed)", "Frequency"])
