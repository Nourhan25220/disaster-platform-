"""Knowledge Explorer: Disaster -> relation -> key concept triples extracted from the documents.

Relations come from the facet each source section belongs to (Causes, Types, Effects,
Hazards, Prevention, Safety). Concepts are TF-IDF key terms of that text, and every triple
records the document where the concept is most frequent.
"""
from __future__ import annotations

import math
import re

import networkx as nx
import pandas as pd

from .disaster_explorer import FACETS

RELATION_LABEL = {
    "Causes": "caused by", "Types": "has type", "Effects": "has effect", "Hazards": "has hazard",
    "Prevention": "reduced by", "Safety": "safety measure",
}
FACET_COLOR = {"Causes": "#f59e0b", "Types": "#a78bfa", "Effects": "#f43f5e", "Hazards": "#fb923c",
               "Prevention": "#22c55e", "Safety": "#38bdf8"}


def build_triples(facet_map, terms, per_facet: int = 8) -> pd.DataFrame:
    rows = []
    for (cat, facet), lst in terms.items():
        if facet not in FACETS:
            continue
        items = facet_map[cat][facet]
        for term, w in lst[:per_facet]:
            pat = re.compile(re.escape(term), re.I)
            best = max(items, key=lambda it: len(pat.findall(it.text)))
            rows.append({"Disaster": cat, "Relation": RELATION_LABEL[facet], "Facet": facet, "Concept": term,
                         "Weight": round(w, 3), "Source": best.filename, "Section": best.heading})
    return pd.DataFrame(rows)


def to_graph(triples: pd.DataFrame) -> nx.Graph:
    g = nx.Graph()
    for _, r in triples.iterrows():
        d, f, c = r["Disaster"], f'{r["Disaster"]}|{r["Facet"]}', f'{r["Disaster"]}|{r["Facet"]}|{r["Concept"]}'
        g.add_node(d, kind="disaster", label=d)
        g.add_node(f, kind="facet", label=r["Relation"], facet=r["Facet"])
        g.add_node(c, kind="concept", label=r["Concept"], facet=r["Facet"], source=r["Source"])
        g.add_edge(d, f)
        g.add_edge(f, c)
    return g


def figure(triples: pd.DataFrame):
    """Plotly network figure (radial layout, no extra dependencies)."""
    import plotly.graph_objects as go

    g = to_graph(triples)
    pos = {}
    disasters = [n for n, d in g.nodes(data=True) if d["kind"] == "disaster"]
    for i, dn in enumerate(disasters):
        ang0 = 2 * math.pi * i / max(1, len(disasters))
        cx, cy = (3.2 * math.cos(ang0), 3.2 * math.sin(ang0)) if len(disasters) > 1 else (0, 0)
        pos[dn] = (cx, cy)
        facs = [n for n in g.neighbors(dn)]
        for j, fn in enumerate(sorted(facs)):
            a = 2 * math.pi * j / max(1, len(facs))
            fx, fy = cx + 1.0 * math.cos(a), cy + 1.0 * math.sin(a)
            pos[fn] = (fx, fy)
            cons = [n for n in g.neighbors(fn) if n != dn]
            for k, cn in enumerate(cons):
                spread = (k - (len(cons) - 1) / 2) * 0.22
                pos[cn] = (cx + 1.9 * math.cos(a + spread), cy + 1.9 * math.sin(a + spread))
    ex, ey = [], []
    for u, v in g.edges():
        ex += [pos[u][0], pos[v][0], None]
        ey += [pos[u][1], pos[v][1], None]
    fig = go.Figure(go.Scatter(x=ex, y=ey, mode="lines", line=dict(width=0.8, color="rgba(148,163,184,0.45)"), hoverinfo="none"))
    for kind, size in (("disaster", 34), ("facet", 17), ("concept", 9)):
        nodes = [n for n, d in g.nodes(data=True) if d["kind"] == kind]
        fig.add_trace(go.Scatter(
            x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes],
            mode="markers+text" if kind != "concept" else "markers",
            text=[g.nodes[n]["label"] for n in nodes], textposition="top center",
            textfont=dict(color="#e2e8f0", size=13 if kind == "disaster" else 10),
            hovertext=[g.nodes[n]["label"] + (f' (source: {g.nodes[n]["source"]})' if kind == "concept" else "") for n in nodes],
            hoverinfo="text", name=kind.title(),
            marker=dict(size=size, color=["#3b82f6" if kind == "disaster" else FACET_COLOR.get(g.nodes[n].get("facet"), "#94a3b8") for n in nodes],
                        line=dict(width=1, color="#0b1426"))))
    fig.update_layout(height=720, showlegend=False, margin=dict(l=0, r=0, t=10, b=0),
                      xaxis=dict(visible=False), yaxis=dict(visible=False, scaleanchor="x"),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig
