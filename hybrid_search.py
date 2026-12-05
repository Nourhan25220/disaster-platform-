"""Hybrid search: min-max normalise keyword and semantic scores, then weighted sum."""
from __future__ import annotations

import numpy as np


def minmax(values: dict[str, float]) -> dict[str, float]:
    if not values:
        return {}
    arr = np.array(list(values.values()), dtype=float)
    lo, hi = arr.min(), arr.max()
    if hi - lo < 1e-12:
        return {k: 0.0 for k in values}
    return {k: float((v - lo) / (hi - lo)) for k, v in values.items()}


def hybrid_scores(keyword: dict[str, float], semantic: dict[str, float], w_keyword: float = 0.5) -> dict[str, float]:
    w_keyword = min(max(w_keyword, 0.0), 1.0)
    kn, sn = minmax(keyword), minmax(semantic)
    ids = set(kn) | set(sn)
    return {i: w_keyword * kn.get(i, 0.0) + (1 - w_keyword) * sn.get(i, 0.0) for i in ids}
