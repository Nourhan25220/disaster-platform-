"""Home dashboard. Run with:  streamlit run app.py"""
import plotly.express as px
import streamlit as st

import config
from src import ui

ui.setup("Home", "🌐")
eng = ui.load_engine_or_stop()

ui.hero("🌐 Natural Disaster Intelligence Platform",
        "Search, explore and compare five types of natural disasters across 40 source documents, "
        "using keyword (TF-IDF), semantic (Sentence Transformers + ChromaDB) and hybrid retrieval.")

c = st.columns(4)
ui.stat(c[0], len(eng.docs), "Documents")
ui.stat(c[1], len(config.CATEGORY_NAMES), "Disaster categories")
ui.stat(c[2], f'{eng.vocab["vocabulary_stemmed"]:,}', "Indexed terms (stemmed)")
ui.stat(c[3], f"{config.EMBEDDING_DIM}-d", f"Embeddings · {config.EMBEDDING_MODEL}")

st.write("")
left, right = st.columns([3, 2])
with left:
    st.subheader("About the system")
    st.markdown(
        "- **Keyword search**: documents are lower-cased, stripped of stopwords and Porter-stemmed, then weighted "
        "with TF-IDF and ranked by cosine similarity.\n"
        "- **Semantic search**: each document is a 384-dimensional `all-MiniLM-L6-v2` vector stored in a persistent "
        "ChromaDB collection; the query is embedded and the nearest vectors are returned.\n"
        "- **Hybrid search**: both score lists are min-max normalised and combined with a weight you control.\n"
        "- **Safety Assistant**: retrieval-augmented answers that cite the real passages they came from.")
    st.subheader("Categories")
    cats = st.columns(5)
    for col, name in zip(cats, config.CATEGORY_NAMES):
        n = sum(1 for d in eng.docs if d.category == name)
        ui.card(col, f"{config.CATEGORY_ICONS[name]} {name}", f"{n} documents")
with right:
    dist = eng.doc_table.groupby("Category").size().reset_index(name="Documents")
    fig = px.pie(dist, names="Category", values="Documents", hole=0.55, color="Category", color_discrete_map=ui.CAT_COLORS)
    fig.update_layout(**ui.PLOTLY_LAYOUT, title="Documents by category", height=330)
    st.plotly_chart(fig, use_container_width=True)

st.subheader("Quick navigation")
nav = [("pages/1_Smart_Search.py", "🔎 Smart Search", "Keyword, semantic and hybrid retrieval."),
       ("pages/2_Disaster_Explorer.py", "🧭 Disaster Explorer", "Causes, types, effects, hazards, safety."),
       ("pages/3_Disaster_Comparison.py", "⚖️ Comparison", "Compare two disasters side by side."),
       ("pages/4_Knowledge_Explorer.py", "🕸️ Knowledge Explorer", "Relationship graph from the documents."),
       ("pages/5_Safety_Assistant.py", "🛟 Safety Assistant", "Grounded Q&A with sources."),
       ("pages/6_Analytics.py", "📊 Analytics", "Corpus statistics and evaluation.")]
cols = st.columns(3)
for i, (path, title, desc) in enumerate(nav):
    with cols[i % 3]:
        ui.card(st, title, desc)
        st.page_link(path, label=f"Open {title.split(' ', 1)[1]}")
        st.write("")

wc = eng.doc_table.groupby("Category")["Words"].sum().reset_index()
fig = px.bar(wc, x="Category", y="Words", color="Category", color_discrete_map=ui.CAT_COLORS)
fig.update_layout(**ui.PLOTLY_LAYOUT, title="Total words per category", height=320, showlegend=False)
st.plotly_chart(fig, use_container_width=True)
