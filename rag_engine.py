"""RAG Safety Assistant: hybrid passage retrieval -> grounded LLM answer (or retrieval-only fallback)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import config

from . import llm_provider
from .hybrid_search import hybrid_scores
from .keyword_search import KeywordIndex

SYSTEM_PROMPT = (
    "You are a safety assistant for a natural-disaster knowledge base. Answer ONLY using the numbered "
    "context passages. Do not use outside knowledge. Cite the passages you use like [1] or [2][3] after the "
    "sentence they support. If the passages do not contain enough information to answer, reply exactly: "
    "'The documents do not contain enough information to answer this question.' Be concise and practical."
)


@dataclass
class RagResult:
    question: str
    passages: list[dict] = field(default_factory=list)
    answer: str | None = None
    mode: str = "retrieval-only"       # "llm" | "retrieval-only" | "insufficient"
    provider: str | None = None
    cited: list[int] = field(default_factory=list)
    note: str | None = None


class RagEngine:
    def __init__(self, docs, semantic):
        self.semantic = semantic
        from .document_loader import make_passages
        self.passages = [p for d in docs for p in make_passages(d)]
        self.by_id = {p["id"]: p for p in self.passages}
        self.kw = KeywordIndex([p["id"] for p in self.passages], [p["text"] for p in self.passages])

    def retrieve(self, question: str, k: int = 5, category: str | None = None) -> list[dict]:
        sem = {p["id"]: p["score"] for p in self.semantic.passage_scores(question, n=len(self.passages), category=category)}
        kw_all = dict(zip(self.kw.ids, self.kw.scores(question)))
        kw = {i: kw_all[i] for i in sem}                       # same candidate set (respects category filter)
        hyb = hybrid_scores(kw, sem, 0.4)
        top = sorted(hyb, key=lambda i: -hyb[i])[:k]
        return [{**self.by_id[i], "semantic": sem[i], "keyword": kw[i], "score": hyb[i]} for i in top]

    def answer(self, question: str, k: int = 5, category: str | None = None) -> RagResult:
        question = (question or "").strip()
        res = RagResult(question)
        if not question:
            res.mode, res.note = "insufficient", "Please type a question."
            return res
        res.passages = self.retrieve(question, k, category)
        best_sem = max((p["semantic"] for p in res.passages), default=0.0)
        if best_sem < config.MIN_RELEVANCE:
            res.mode = "insufficient"
            res.answer = "The documents do not contain enough information to answer this question."
            return res
        provider = llm_provider.active_provider()
        if not provider:
            res.note = "No LLM API key configured - showing the most relevant passages from the documents instead of a generated answer."
            return res
        context = "\n\n".join(f"[{i}] ({p['filename']} - {p['section']})\n{p['text']}" for i, p in enumerate(res.passages, 1))
        try:
            text, label = llm_provider.generate(SYSTEM_PROMPT, f"Context passages:\n{context}\n\nQuestion: {question}")
        except llm_provider.LLMError as e:
            res.note = f"LLM unavailable ({e}) - showing retrieved passages instead."
            return res
        res.answer, res.provider, res.mode = text, label, "llm"
        res.cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text) if 1 <= int(n) <= len(res.passages)})
        return res
