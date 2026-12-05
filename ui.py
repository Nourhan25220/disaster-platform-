"""Shared Streamlit styling and helpers (dark navy / blue theme)."""
from __future__ import annotations

import streamlit as st

import config

CSS = """
<style>
:root { --navy:#0b1426; --navy2:#111d36; --card:#14213d; --line:#243457; --blue:#3b82f6; --sky:#38bdf8; --text:#e2e8f0; --muted:#94a3b8; }
.stApp { background: radial-gradient(1200px 600px at 10% -10%, #162447 0%, #0b1426 55%); }
section[data-testid="stSidebar"] { background: #0a1122; border-right: 1px solid var(--line); }
h1,h2,h3 { letter-spacing:-0.01em; }
.hero { padding: 28px 32px; border-radius: 18px; border:1px solid var(--line);
  background: linear-gradient(135deg, rgba(59,130,246,.22), rgba(56,189,248,.06) 60%, rgba(20,33,61,.9)); margin-bottom: 18px;}
.hero h1 { margin:0 0 6px 0; font-size: 2.1rem; }
.hero p { margin:0; color: var(--muted); font-size: 1.02rem; }
.card { background: var(--card); border:1px solid var(--line); border-radius:14px; padding:16px 18px; height:100%; }
.card h4 { margin:0 0 6px 0; font-size:1.05rem; }
.card p { margin:0; color:var(--muted); font-size:.92rem; }
.stat { background: var(--card); border:1px solid var(--line); border-radius:14px; padding:14px 18px; text-align:left; }
.stat .v { font-size:1.9rem; font-weight:700; color: var(--sky); line-height:1.1; }
.stat .l { color: var(--muted); font-size:.85rem; }
.pill { display:inline-block; padding:2px 10px; border-radius:999px; font-size:.78rem; margin-right:6px;
  background:rgba(59,130,246,.18); color:#bfdbfe; border:1px solid rgba(59,130,246,.45); }
.pill.green { background:rgba(34,197,94,.15); color:#bbf7d0; border-color:rgba(34,197,94,.4); }
.result { background: var(--card); border:1px solid var(--line); border-left:4px solid var(--blue); border-radius:12px; padding:12px 16px; margin-bottom:6px; }
.result .t { font-weight:600; font-size:1.05rem; }
.result .m { color: var(--muted); font-size:.85rem; margin-top:2px; }
mark { background:#facc15; color:#111827; padding:0 2px; border-radius:3px; }
.src { color: var(--muted); font-size:.82rem; }
div[data-testid="stExpander"] { border:1px solid var(--line); border-radius:12px; background: rgba(20,33,61,.55); }
</style>
"""

PLOTLY_LAYOUT = dict(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                     font=dict(color="#e2e8f0"), margin=dict(l=10, r=10, t=40, b=10))
PALETTE = ["#3b82f6", "#38bdf8", "#22c55e", "#f59e0b", "#f43f5e"]
CAT_COLORS = dict(zip(config.CATEGORY_NAMES, PALETTE))


def setup(title: str, icon: str):
    st.set_page_config(page_title=f"{title} | Natural Disaster Intelligence Platform", page_icon=icon, layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    with st.sidebar:
        st.markdown("### 🌐 Disaster Intelligence")
        st.caption("Information Retrieval project · 40 documents · 5 disaster types")


def hero(title: str, subtitle: str):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def stat(col, value, label):
    col.markdown(f'<div class="stat"><div class="v">{value}</div><div class="l">{label}</div></div>', unsafe_allow_html=True)


def card(col, title, text):
    col.markdown(f'<div class="card"><h4>{title}</h4><p>{text}</p></div>', unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading documents and the vector store (first run downloads the embedding model)...")
def get_engine():
    from src.engine import Engine
    return Engine()


def load_engine_or_stop():
    try:
        return get_engine()
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()
    except Exception as e:  # keep the UI alive with a readable message
        st.error(f"Could not start the engine: {e}")
        st.stop()
