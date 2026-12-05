import pandas as pd
import plotly.express as px
import streamlit as st

import config
from src import analytics, ui

ui.setup("Analytics", "📊")
eng = ui.load_engine_or_stop()
ui.hero("📊 Analytics & Evaluation", "Corpus statistics, plus the results of the existing keyword vs semantic experiment.")

v = eng.vocab
c = st.columns(5)
ui.stat(c[0], v["documents"], "Documents")
ui.stat(c[1], f'{v["total_tokens"]:,}', "Total words")
ui.stat(c[2], f'{v["vocabulary_raw"]:,}', "Vocabulary (raw)")
ui.stat(c[3], f'{v["vocabulary_no_stopwords"]:,}', "After stopword removal")
ui.stat(c[4], f'{v["vocabulary_stemmed"]:,}', "After stemming (terms)")
st.write("")

t1, t2, t3 = st.tabs(["Vocabulary & distribution", "Search performance", "Keyword vs Semantic"])
with t1:
    a, b = st.columns(2)
    dist = eng.doc_table.groupby("Category").size().reset_index(name="Documents")
    fig = px.bar(dist, x="Category", y="Documents", color="Category", color_discrete_map=ui.CAT_COLORS)
    fig.update_layout(**ui.PLOTLY_LAYOUT, title="Documents per category", showlegend=False, height=340)
    a.plotly_chart(fig, use_container_width=True)
    fig = px.box(eng.doc_table, x="Category", y="Words", color="Category", color_discrete_map=ui.CAT_COLORS, points="all", hover_data=["Title"])
    fig.update_layout(**ui.PLOTLY_LAYOUT, title="Document length (words)", showlegend=False, height=340)
    b.plotly_chart(fig, use_container_width=True)
    a, b = st.columns(2)
    top = analytics.top_terms_df(v, 20)
    fig = px.bar(top[::-1], x="Frequency", y="Term (stemmed)", orientation="h", color_discrete_sequence=["#3b82f6"])
    fig.update_layout(**ui.PLOTLY_LAYOUT, title="Top 20 terms", height=480)
    a.plotly_chart(fig, use_container_width=True)
    freqs = sorted(v["term_freq"].values(), reverse=True)
    z = pd.DataFrame({"Rank": range(1, len(freqs) + 1), "Frequency": freqs})
    fig = px.line(z, x="Rank", y="Frequency", log_x=True, log_y=True, color_discrete_sequence=["#38bdf8"])
    fig.update_layout(**ui.PLOTLY_LAYOUT, title="Term frequency vs rank (Zipf curve)", height=480)
    b.plotly_chart(fig, use_container_width=True)
    st.dataframe(eng.doc_table.drop(columns=["File"]), use_container_width=True, hide_index=True)

ref = pd.DataFrame(config.REFERENCE_EVAL)
with t2:
    st.info("These values come from the **existing five-query Colab experiment** (precision/recall/MAP/MRR with the project's relevance judgments). They are reference values, **not live evaluation results**.")
    st.dataframe(ref.style.format({"Keyword Search": "{:.4f}", "Semantic Search": "{:.4f}"}), use_container_width=True, hide_index=True)
with t3:
    m = ref.melt("Metric", var_name="Method", value_name="Score")
    fig = px.bar(m, x="Metric", y="Score", color="Method", barmode="group", color_discrete_sequence=["#f59e0b", "#3b82f6"], text_auto=".3f")
    fig.update_layout(**ui.PLOTLY_LAYOUT, title="Keyword vs Semantic (reference experiment, 5 queries)", height=400, yaxis_range=[0, 1.1])
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("**Live agreement check** (not an accuracy measure): how much do the two methods' top-5 overlap for a query you type?")
    q = st.text_input("Query", "what causes floods and how can flood risks be reduced?")
    if q.strip():
        kw = [x["doc"].doc_id for x in eng.search(q, "keyword", 5)]
        sm = [x["doc"].doc_id for x in eng.search(q, "semantic", 5)]
        st.write(f"Keyword top-5: {kw}  \nSemantic top-5: {sm}  \nOverlap: **{len(set(kw) & set(sm))}/5**")
