"""Semantic search: Sentence Transformers (all-MiniLM-L6-v2) + persistent ChromaDB.

Two collections are stored in vector_store/:
  natural_disasters_semantic  - one embedding per document (mean of its passage embeddings)
  natural_disasters_passages  - one embedding per passage (used for RAG)
build_index() is idempotent: documents are upserted by ID and a manifest hash prevents re-indexing.
"""
from __future__ import annotations

import json

import numpy as np

import config
from .document_loader import Document, make_passages

_model = None


def get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(config.EMBEDDING_MODEL)
    return _model


def embed(texts: list[str]) -> np.ndarray:
    return get_model().encode(texts, normalize_embeddings=True, show_progress_bar=False)


def get_client():
    import chromadb
    config.VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(config.VECTOR_STORE_DIR))


def _manifest_path():
    return config.VECTOR_STORE_DIR / "manifest.json"


def _corpus_hash(docs: list[Document]) -> str:
    import hashlib
    h = hashlib.md5(config.EMBEDDING_MODEL.encode())
    for d in docs:
        h.update(d.doc_id.encode() + d.content_hash.encode())
    return h.hexdigest()


def index_is_current(docs: list[Document]) -> bool:
    try:
        m = json.loads(_manifest_path().read_text())
        client = get_client()
        return (
            m.get("corpus_hash") == _corpus_hash(docs)
            and client.get_collection(config.DOC_COLLECTION).count() == len(docs)
            and client.get_collection(config.PASSAGE_COLLECTION).count() == m.get("passages")
        )
    except Exception:
        return False


def build_index(docs: list[Document], force: bool = False, log=print) -> dict:
    """Create / refresh the persistent vector store. Safe to run many times (no duplicates)."""
    if not force and index_is_current(docs):
        log("Vector store already up to date - nothing to do.")
        return {"status": "up-to-date"}
    client = get_client()
    for name in (config.DOC_COLLECTION, config.PASSAGE_COLLECTION):
        try:
            client.delete_collection(name)
        except Exception:
            pass
    meta = {"hnsw:space": "cosine"}
    doc_col = client.create_collection(config.DOC_COLLECTION, metadata=meta)
    pas_col = client.create_collection(config.PASSAGE_COLLECTION, metadata=meta)

    all_passages = []
    for d in docs:
        all_passages += make_passages(d)
    log(f"Embedding {len(all_passages)} passages from {len(docs)} documents with {config.EMBEDDING_MODEL} ...")
    p_emb = embed([p["text"] for p in all_passages])
    pas_col.add(
        ids=[p["id"] for p in all_passages],
        embeddings=p_emb.tolist(),
        documents=[p["text"] for p in all_passages],
        metadatas=[{k: p[k] for k in ("doc_id", "filename", "title", "category", "section")} for p in all_passages],
    )
    ids, vecs, texts, metas = [], [], [], []
    for d in docs:
        idx = [i for i, p in enumerate(all_passages) if p["doc_id"] == d.doc_id]
        v = p_emb[idx].mean(axis=0)
        v = v / np.linalg.norm(v)
        ids.append(d.doc_id); vecs.append(v.tolist()); texts.append(d.text[:2000])
        metas.append({"doc_id": d.doc_id, "filename": d.filename, "title": d.title, "category": d.category})
    doc_col.add(ids=ids, embeddings=vecs, documents=texts, metadatas=metas)
    _manifest_path().write_text(json.dumps({
        "corpus_hash": _corpus_hash(docs), "model": config.EMBEDDING_MODEL, "dim": config.EMBEDDING_DIM,
        "documents": len(docs), "passages": len(all_passages)}, indent=2))
    log(f"Done: {doc_col.count()} document vectors, {pas_col.count()} passage vectors in {config.VECTOR_STORE_DIR}")
    return {"status": "built", "documents": len(docs), "passages": len(all_passages)}


class SemanticIndex:
    def __init__(self, docs: list[Document]):
        if not index_is_current(docs):
            build_index(docs)
        client = get_client()
        self.doc_col = client.get_collection(config.DOC_COLLECTION)
        self.pas_col = client.get_collection(config.PASSAGE_COLLECTION)
        self.doc_ids = [d.doc_id for d in docs]

    def doc_scores(self, query: str) -> dict[str, float]:
        """Cosine similarity for every document (ChromaDB vector search over all 40)."""
        q = embed([query])
        n = self.doc_col.count()
        r = self.doc_col.query(query_embeddings=q.tolist(), n_results=n)
        return {i: 1.0 - d for i, d in zip(r["ids"][0], r["distances"][0])}

    def search(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        s = self.doc_scores(query)
        return sorted(s.items(), key=lambda x: -x[1])[:k]

    def passage_scores(self, query: str, n: int = 40, category: str | None = None) -> list[dict]:
        q = embed([query])
        kw = {"where": {"category": category}} if category else {}
        r = self.pas_col.query(query_embeddings=q.tolist(), n_results=n, **kw)
        return [
            {"id": i, "text": t, "score": 1.0 - d, **m}
            for i, t, d, m in zip(r["ids"][0], r["documents"][0], r["distances"][0], r["metadatas"][0])
        ]
