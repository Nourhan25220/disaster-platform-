import pandas as pd
import streamlit as st

import config
from src import ui
from src.engine import highlight

ui.setup("Smart Search", "🔎")
eng = ui.load_engine_or_stop()
ui.hero("🔎 Smart Search Engine", "Keyword (TF-IDF), semantic (MiniLM + ChromaDB) or hybrid retrieval over the 40 documents.")

SAMPLES = ["earthquake causes and effects", "how do hurricanes form", "wildfire prevention and defensible space",
           "volcanic ash hazards", "flood warning and safety", "difference between tornado and hurricane"]
if "q" not in st.session_state:
    st.session_state.q = ""

with st.sidebar:
    st.subheader("Search settings")
    mode = st.radio("Method", ["Hybrid", "Keyword", "Semantic"], index=0)
    k = st.slider("Top K results", 1, 15, 5)
    w = st.slider("Keyword weight (hybrid)", 0.0, 1.0, 0.5, 0.05, disabled=mode != "Hybrid",
                  help="Semantic weight = 1 - keyword weight")
    cat = st.selectbox("Category filter", ["All"] + config.CATEGORY_NAMES)
    st.caption("Sample queries")
    for s in SAMPLES:
        if st.button(s, key=s, use_container_width=True):
            st.session_state.q = s

query = st.text_input("Search query", key="q", placeholder="e.g. earthquake causes and effects")
if not query.strip():
    st.info("Type a query or pick a sample from the sidebar.")
    st.stop()

results = eng.search(query, mode.lower(), k, w, None if cat == "All" else cat)
if not results:
    st.warning("No matching documents. Try different words or use Semantic/Hybrid search.")
    st.stop()

if mode == "Hybrid":
    st.caption(f"Hybrid score = {w:.0%} × normalised keyword + {1 - w:.0%} × normalised semantic (min-max over all 40 documents).")
else:
    st.caption("Keyword score = TF-IDF cosine similarity." if mode == "Keyword" else "Semantic score = cosine similarity from ChromaDB.")

for rank, r in enumerate(results, 1):
    d = r["doc"]
    st.markdown(
        f'<div class="result"><div class="t">{rank}. {d.title}</div>'
        f'<div class="m"><span class="pill">{config.CATEGORY_ICONS[d.category]} {d.category}</span>'
        f'<span class="pill green">{mode}</span> score <b>{r["score"]:.4f}</b> · <span class="src">{d.doc_id} · {d.filename}</span></div></div>',
        unsafe_allow_html=True)
    with st.expander("Preview document"):
        for s in d.sections[:6]:
            st.markdown(f"**{s.heading}**")
            st.markdown(highlight(s.text[:700] + ("..." if len(s.text) > 700 else ""), query), unsafe_allow_html=True)

with st.expander("Compare the three methods for this query"):
    rows = []
    for m in ("keyword", "semantic", "hybrid"):
        rs = eng.search(query, m, k, w)
        rows += [{"Method": m.title(), "Rank": i, "Document": x["doc"].doc_id, "Title": x["doc"].title, "Score": round(x["score"], 4)}
                 for i, x in enumerate(rs, 1)]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
