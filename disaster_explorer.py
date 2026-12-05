"""Disaster Explorer: group the real document sections of each disaster into facets
(causes, types, effects, hazards, prevention, safety). Nothing is generated: every item is
text taken from a source document, with its filename and section heading.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from .document_loader import Document
from .preprocessing import split_sentences

FACETS = ["Causes", "Types", "Effects", "Hazards", "Prevention", "Safety"]

# (heading regex, document-title regex) per facet
_RULES = {
    "Causes": (r"cause|formation|form\b|how .* form|ignition|rainfall|tectonic|magma|hotspot|boundar|ingredient|condition|snowmelt|urbaniz|drought|weather|ocean and atmosphere|disturbance|hydrolog|water cycle",
               r"cause|formation|tectonic|magma generation|weather and climate"),
    "Types": (r"type|classif|style|fault|landform|riverine|flash|coastal|pluvial|shield|strato|cinder|categor|main types",
              r"\btypes\b"),
    "Effects": (r"effect|impact|consequence|economic|ecosystem|public health|environment|social|erosion|losses",
                r"effects|impacts"),
    "Hazards": (r"hazard|wind|surge|ashfall|lava|pyroclastic|gases|lahar|landslide|debris|tsunami|danger|ballistic",
                r"hazards"),
    "Prevention": (r"forecast|warning system|monitor|prevent|mitigat|protection|defensible|fire-resistant|fuel management|fuel treatment|resilien|reduc|building|planning|prediction|detection|mapping|alert levels|satellite",
                   r"prediction|prevention|forecasting|monitoring|detection|risk reduction|measurement|mapping"),
    "Safety": (r"before|during|after|prepar|evacuat|safe|recover|emergency|staying|returning|watches and warnings|choosing the right",
               r"safety|preparedness"),
}
_PRIORITY = ["Safety", "Prevention", "Hazards", "Effects", "Types", "Causes"]


def facets_for(doc: Document, heading: str) -> list[str]:
    """Facets a section belongs to. Heading match first, then the document title, else none."""
    h = heading.lower()
    if h in ("overview", "summary", "conclusion", "key terms"):
        found = []
    else:
        found = [f for f in _PRIORITY if re.search(_RULES[f][0], h)]
        if found:
            return found[:2]
    t = doc.title.lower()
    for f in _PRIORITY:
        if re.search(_RULES[f][1], t):
            return [f]
    return []


@dataclass
class Item:
    doc_id: str
    filename: str
    doc_title: str
    heading: str
    text: str


def build_facet_map(docs: list[Document]) -> dict[str, dict[str, list[Item]]]:
    """category -> facet -> [Item]"""
    out: dict[str, dict[str, list[Item]]] = defaultdict(lambda: defaultdict(list))
    for d in docs:
        for s in d.sections:
            for f in facets_for(d, s.heading) or ["About"]:
                out[d.category][f].append(Item(d.doc_id, d.filename, d.title, s.heading, s.text))
    return out


_EXTRA_STOP = set(ENGLISH_STOP_WORDS) | {
    "also", "can", "may", "often", "used", "use", "including", "include", "includes", "many", "one", "two",
    "like", "help", "helps", "different", "important", "example", "particular", "usually", "generally",
    "make", "makes", "known", "called", "especially", "within", "wide", "various",
    "earthquake", "earthquakes", "flood", "floods", "flooding", "hurricane", "hurricanes", "tornado", "tornadoes",
    "wildfire", "wildfires", "volcano", "volcanoes", "volcanic", "eruption", "eruptions", "fire", "fires", "hazard", "hazards"}


def key_sentences(items: list[Item], n: int = 4) -> list[tuple[str, Item]]:
    """Extractive summary: the n sentences with the densest frequent content words (original order kept)."""
    sents = [(s, it) for it in items for s in split_sentences(it.text)]
    if not sents:
        return []
    freq = Counter(w for s, _ in sents for w in re.findall(r"[a-z]+", s.lower()) if w not in _EXTRA_STOP)
    scored = []
    for idx, (s, it) in enumerate(sents):
        words = [w for w in re.findall(r"[a-z]+", s.lower()) if w not in _EXTRA_STOP]
        if not words:
            continue
        scored.append((sum(freq[w] for w in words) / (len(words) ** 0.7), idx))
    top = sorted(sorted(scored, reverse=True)[:n], key=lambda x: x[1])
    return [sents[i] for _, i in top]


def top_terms(facet_map: dict[str, dict[str, list[Item]]], per_facet: int = 12) -> dict[tuple[str, str], list[tuple[str, float]]]:
    """TF-IDF key terms (1-2 grams) for every (category, facet) text."""
    keys, texts = [], []
    for cat, facets in facet_map.items():
        for f, items in facets.items():
            keys.append((cat, f))
            texts.append(" ".join(i.text for i in items))
    vec = TfidfVectorizer(stop_words=list(_EXTRA_STOP), ngram_range=(1, 2), token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z\-]{2,}\b",
                          lowercase=True, sublinear_tf=True, max_df=0.6)
    m = vec.fit_transform(texts)
    names = vec.get_feature_names_out()
    result = {}
    for row, key in enumerate(keys):
        r = m[row].toarray().ravel()
        chosen, used = [], set()
        for j in r.argsort()[::-1]:
            if r[j] <= 0 or len(chosen) >= per_facet:
                break
            term = names[j]
            parts = set(term.split())
            if parts & used and len(parts) == 1:
                continue  # skip a unigram already covered by a chosen bigram
            chosen.append((term, float(r[j])))
            used |= parts
        result[key] = chosen
    return result
