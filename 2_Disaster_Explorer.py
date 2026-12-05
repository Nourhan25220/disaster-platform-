import streamlit as st

import config
from src import ui
from src.disaster_explorer import FACETS, key_sentences

ui.setup("Disaster Explorer", "🧭")
eng = ui.load_engine_or_stop()
ui.hero("🧭 Disaster Explorer", "Everything below is extracted from the source documents, with the file it came from.")

tabs = st.tabs([f"{config.CATEGORY_ICONS[c]} {c}" for c in config.CATEGORY_NAMES])
for tab, cat in zip(tabs, config.CATEGORY_NAMES):
    with tab:
        docs = [d for d in eng.docs if d.category == cat]
        st.markdown("**Related documents**")
        cols = st.columns(4)
        for i, d in enumerate(docs):
            cols[i % 4].markdown(f'<div class="card"><h4>{d.title}</h4><p>{d.doc_id} · {d.filename}</p></div>', unsafe_allow_html=True)
        st.write("")
        fm = eng.facet_map[cat]
        about = fm.get("About", [])
        sections = ([("About", about)] if about else []) + [(f, fm.get(f, [])) for f in FACETS]
        for facet, items in sections:
            with st.expander(f"{facet}  ·  {len(items)} source sections", expanded=facet in ("Causes", "Safety")):
                if not items:
                    st.caption("No matching section found in the documents.")
                    continue
                terms = [t for t, _ in eng.terms.get((cat, facet), [])[:10]]
                if terms:
                    st.markdown(" ".join(f'<span class="pill">{t}</span>' for t in terms), unsafe_allow_html=True)
                st.markdown("**Key points**")
                for s, it in key_sentences(items, 4):
                    st.markdown(f"- {s}  \n  <span class='src'>{it.filename} · {it.heading}</span>", unsafe_allow_html=True)
                st.markdown("**Full source sections**")
                for it in items:
                    with st.expander(f"{it.heading} — {it.filename}"):
                        st.write(it.text)
