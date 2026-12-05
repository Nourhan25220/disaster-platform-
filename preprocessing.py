"""Text preprocessing: lowercase, tokenise, stopword removal, Porter stemming
(the same pipeline as the Colab experiments, without needing NLTK data downloads)."""
from __future__ import annotations

import re
from functools import lru_cache

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

STOPWORDS = set(ENGLISH_STOP_WORDS)
_stemmer = PorterStemmer()
TOKEN = re.compile(r"[a-z]+")


@lru_cache(maxsize=50000)
def stem(word: str) -> str:
    return _stemmer.stem(word)


def tokenize(text: str, stem_words: bool = True, remove_stopwords: bool = True) -> list[str]:
    toks = TOKEN.findall(text.lower())
    if remove_stopwords:
        toks = [t for t in toks if t not in STOPWORDS and len(t) > 1]
    return [stem(t) for t in toks] if stem_words else toks


def preprocess(text: str) -> str:
    return " ".join(tokenize(text))


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.split()) >= 5]
