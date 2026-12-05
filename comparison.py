"""Disaster Comparison: side-by-side facet text, key terms and overlap between two disasters."""
from __future__ import annotations

import pandas as pd

from .disaster_explorer import FACETS, Item, key_sentences

# Comparison dimension -> facet(s) it is drawn from
DIMENSIONS = {
    "Causes": ["Causes"],
    "Formation processes": ["Causes", "Types"],
    "Environmental effects": ["Effects"],
    "Human impacts": ["Effects"],
    "Major hazards": ["Hazards"],
    "Prevention methods": ["Prevention"],
    "Safety recommendations": ["Safety"],
}
_HUMAN = ("people", "communit", "health", "economic", "life", "lives", "social", "casualt", "injur", "homes", "infrastructure")
_ENV = ("environment", "ecosystem", "soil", "water", "landscape", "vegetation", "habitat", "air", "ground", "erosion", "coast")


def _pick(items: list[Item], dim: str) -> list[Item]:
    if dim == "Human impacts":
        sel = [i for i in items if any(k in (i.heading + i.text[:200]).lower() for k in _HUMAN)]
        return sel or items
    if dim == "Environmental effects":
        sel = [i for i in items if any(k in (i.heading + i.text[:200]).lower() for k in _ENV)]
        return sel or items
    return items


def compare(facet_map, a: str, b: str, n: int = 3) -> pd.DataFrame:
    rows = []
    for dim, facets in DIMENSIONS.items():
        row = {"Dimension": dim}
        for cat in (a, b):
            items = [i for f in facets for i in facet_map.get(cat, {}).get(f, [])]
            items = _pick(items, dim)
            sents = key_sentences(items, n)
            row[cat] = " ".join(s for s, _ in sents) or "No matching passage in the documents."
            row[f"{cat} sources"] = ", ".join(sorted({it.filename for _, it in sents})) or "-"
        rows.append(row)
    return pd.DataFrame(rows)


def coverage(facet_map, a: str, b: str) -> pd.DataFrame:
    """Words of source text per facet for each disaster (used for the bar/radar chart)."""
    rows = []
    for f in FACETS:
        rows.append({"Facet": f,
                     a: sum(len(i.text.split()) for i in facet_map.get(a, {}).get(f, [])),
                     b: sum(len(i.text.split()) for i in facet_map.get(b, {}).get(f, []))})
    return pd.DataFrame(rows)


def term_overlap(terms, a: str, b: str) -> dict:
    """Shared and distinctive key terms across all facets of two disasters."""
    def collect(cat):
        out = {}
        for (c, f), lst in terms.items():
            if c == cat:
                for t, w in lst:
                    out[t] = max(out.get(t, 0), w)
        return out
    ta, tb = collect(a), collect(b)
    shared = sorted(set(ta) & set(tb), key=lambda t: -(ta[t] + tb[t]))
    only_a = sorted(set(ta) - set(tb), key=lambda t: -ta[t])
    only_b = sorted(set(tb) - set(ta), key=lambda t: -tb[t])
    jacc = len(shared) / max(1, len(set(ta) | set(tb)))
    return {"shared": shared, "only_a": only_a, "only_b": only_b, "jaccard": jacc}
