import plotly.graph_objects as go
import streamlit as st

import config
from src import comparison, ui

ui.setup("Disaster Comparison", "⚖️")
eng = ui.load_engine_or_stop()
ui.hero("⚖️ Disaster Comparison", "Pick two disaster types. Each cell is the most representative text found in the documents.")

c1, c2 = st.columns(2)
a = c1.selectbox("First disaster", config.CATEGORY_NAMES, index=0)
b = c2.selectbox("Second disaster", config.CATEGORY_NAMES, index=1)
if a == b:
    st.warning("Choose two different disasters.")
    st.stop()

ov = comparison.term_overlap(eng.terms, a, b)
m = st.columns(3)
ui.stat(m[0], len(ov["shared"]), "Shared key terms")
ui.stat(m[1], f'{ov["jaccard"]:.0%}', "Key-term overlap (Jaccard)")
ui.stat(m[2], len(ov["only_a"]) + len(ov["only_b"]), "Distinctive key terms")

st.subheader("Comparison table")
df = comparison.compare(eng.facet_map, a, b)
for _, row in df.iterrows():
    with st.expander(row["Dimension"], expanded=row["Dimension"] in ("Causes", "Major hazards")):
        x, y = st.columns(2)
        x.markdown(f"**{config.CATEGORY_ICONS[a]} {a}**")
        x.write(row[a]); x.caption(row[f"{a} sources"])
        y.markdown(f"**{config.CATEGORY_ICONS[b]} {b}**")
        y.write(row[b]); y.caption(row[f"{b} sources"])
st.download_button("Download table (CSV)", df.to_csv(index=False).encode("utf-8"), "comparison.csv", "text/csv")

st.subheader("Charts")
cov = comparison.coverage(eng.facet_map, a, b)
ch1, ch2 = st.columns(2)
fig = go.Figure()
for cat in (a, b):
    fig.add_bar(name=cat, x=cov["Facet"], y=cov[cat], marker_color=ui.CAT_COLORS[cat])
fig.update_layout(**ui.PLOTLY_LAYOUT, barmode="group", title="Words of source text per facet", height=380)
ch1.plotly_chart(fig, use_container_width=True)
fig = go.Figure()
for cat in (a, b):
    fig.add_trace(go.Scatterpolar(r=cov[cat].tolist() + [cov[cat].iloc[0]], theta=cov["Facet"].tolist() + [cov["Facet"].iloc[0]],
                                  name=cat, fill="toself", line_color=ui.CAT_COLORS[cat], opacity=0.6))
fig.update_layout(**ui.PLOTLY_LAYOUT, title="Coverage profile", height=380)
ch2.plotly_chart(fig, use_container_width=True)

st.subheader("Key terms")
t1, t2, t3 = st.columns(3)
for col, title, items in ((t1, f"Only {a}", ov["only_a"][:15]), (t2, "Shared", ov["shared"][:15]), (t3, f"Only {b}", ov["only_b"][:15])):
    col.markdown(f"**{title}**")
    col.markdown(" ".join(f'<span class="pill">{t}</span>' for t in items) or "_none_", unsafe_allow_html=True)

st.subheader("Summary")
st.markdown(
    f"**{a}** and **{b}** share {len(ov['shared'])} key terms ({ov['jaccard']:.0%} overlap). "
    f"Terms most specific to {a}: {', '.join(ov['only_a'][:5]) or '-'}. "
    f"Terms most specific to {b}: {', '.join(ov['only_b'][:5]) or '-'}. "
    "(Computed from TF-IDF key terms of the source documents.)")
