"""Single entry point that wires every module together (cached by Streamlit in ui.get_engine)."""
from __future__ import annotations

import re
from html import escape

from . import analytics, comparison, disaster_explorer, knowledge_graph
from .document_loader import load_documents
from .hybrid_search import hybrid_scores
from .keyword_search import KeywordIndex
from .preprocessing import stem, STOPWORDS
from .rag_engine import RagEngine
from .semantic_search import SemanticIndex


class Engine:
    def __init__(self):
        self.docs = load_documents()
        self.by_id = {d.doc_id: d for d in self.docs}
        self.keyword = KeywordIndex([d.doc_id for d in self.docs], [d.text for d in self.docs])
        self.semantic = SemanticIndex(self.docs)
        self.rag = RagEngine(self.docs, self.semantic)
        self.facet_map = disaster_explorer.build_facet_map(self.docs)
        self.terms = disaster_explorer.top_terms(self.facet_map)
        self.triples = knowledge_graph.build_triples(self.facet_map, self.terms)
        self.vocab = analytics.vocabulary_stats(self.docs)
        self.doc_table = analytics.doc_table(self.docs)

    def search(self, query: str, mode: str = "hybrid", k: int = 5, w_keyword: float = 0.5, category: str | None = None) -> list[dict]:
        """mode: keyword | semantic | hybrid. Returns ranked dicts. Empty query -> []."""
        if not (query or "").strip():
            return []
        kw = dict(zip(self.keyword.ids, self.keyword.scores(query)))
        if mode == "keyword":
            scores = kw
        else:
            sem = self.semantic.doc_scores(query)
            scores = sem if mode == "semantic" else hybrid_scores(kw, sem, w_keyword)
        ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
        out = []
        for doc_id, sc in ranked:
            d = self.by_id[doc_id]
            if category and d.category != category:
                continue
            if mode == "keyword" and sc <= 0:
                continue
            out.append({"doc": d, "score": float(sc), "mode": mode})
            if len(out) >= k:
                break
        return out


def highlight(text: str, query: str) -> str:
    """HTML-escape text and wrap words matching the query (stem-aware) in <mark>."""
    stems = {stem(w) for w in re.findall(r"[a-z]+", query.lower()) if w not in STOPWORDS}
    if not stems:
        return escape(text)

    def repl(m):
        w = m.group(0)
        return f"<mark>{w}</mark>" if stem(w.lower()) in stems else w

    return re.sub(r"[A-Za-z]+", repl, escape(text))
