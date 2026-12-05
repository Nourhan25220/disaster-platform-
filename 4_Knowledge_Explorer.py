import streamlit as st

import config
from src import knowledge_graph as kg
from src import ui
from src.disaster_explorer import FACETS

ui.setup("Knowledge Explorer", "🕸️")
eng = ui.load_engine_or_stop()
ui.hero("🕸️ Knowledge Explorer", "Disaster → relation → concept, extracted from the documents (TF-IDF key terms per section type).")

with st.sidebar:
    st.subheader("Graph filters")
    cats = st.multiselect("Disasters", config.CATEGORY_NAMES, default=config.CATEGORY_NAMES[:1])
    facets = st.multiselect("Relations", FACETS, default=FACETS)
    n = st.slider("Concepts per relation", 3, 8, 5)

df = eng.triples
sel = df[df["Disaster"].isin(cats) & df["Facet"].isin(facets)]
sel = sel.sort_values("Weight", ascending=False).groupby(["Disaster", "Facet"]).head(n)
if sel.empty:
    st.info("Select at least one disaster and one relation.")
    st.stop()

tab1, tab2 = st.tabs(["Network graph", "Relationship table"])
with tab1:
    st.plotly_chart(kg.figure(sel), use_container_width=True)
    st.caption("Blue = disaster · coloured = relation type · small dots = concepts (hover to see the source file).")
with tab2:
    st.dataframe(sel[["Disaster", "Relation", "Concept", "Source", "Section"]], use_container_width=True, hide_index=True)
    st.download_button("Download triples (CSV)", sel.to_csv(index=False).encode("utf-8"), "knowledge_triples.csv", "text/csv")
