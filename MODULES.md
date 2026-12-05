# Module guide (for the presentation)

| Module | What it does |
|---|---|
| `config.py` | Paths, model name, ChromaDB collection names, LLM settings read from `.env`, reference evaluation values. |
| `src/document_loader.py` | Reads the 40 DOCX/TXT files, keeps filename, category, title and sections (Heading 1 blocks); drops boilerplate and reference lists; builds ~110-word passages with provenance. |
| `src/preprocessing.py` | Lowercase, tokenise, stopword removal, Porter stemming (same pipeline as the Colab practical). |
| `src/keyword_search.py` | Keyword retrieval: TF-IDF weights + cosine similarity with scikit-learn. |
| `src/semantic_search.py` | Embeds with `all-MiniLM-L6-v2` (384-d), stores vectors in persistent ChromaDB (document and passage collections), idempotent indexing, semantic top-K. |
| `src/hybrid_search.py` | Min-max normalises keyword and semantic scores and combines them with a user-set weight (default 50/50). |
| `src/disaster_explorer.py` | Groups document sections into Causes, Types, Effects, Hazards, Prevention, Safety; extractive key sentences; TF-IDF key terms. |
| `src/comparison.py` | Side-by-side comparison of two disasters: text per dimension, coverage chart data, shared vs distinctive terms. |
| `src/knowledge_graph.py` | Builds Disaster -> relation -> concept triples and a Plotly network graph with source files. |
| `src/rag_engine.py` | Retrieval-augmented generation: hybrid passage retrieval, grounded prompt, citations, "not enough information" rule, retrieval-only fallback. |
| `src/llm_provider.py` | Gemini / OpenAI through environment variables; errors handled without exposing keys. |
| `src/analytics.py` | Vocabulary statistics, document table, top terms. |
| `src/engine.py` | Wires all modules together; search entry point and keyword highlighting. |
| `src/ui.py` | Dark navy theme, cards, shared layout. |
| `app.py`, `pages/` | Streamlit Home + six pages (Smart Search, Explorer, Comparison, Knowledge, Safety Assistant, Analytics). |
| `scripts/build_index.py` | Builds the persistent vector store. |
| `tests/` | Sample queries and an end-to-end smoke test. |

## Pipeline in one line
DOCX -> sections/passages -> (a) stemmed TF-IDF index  and  (b) MiniLM embeddings in ChromaDB -> keyword / semantic / hybrid ranking -> UI, RAG assistant, explorer.
