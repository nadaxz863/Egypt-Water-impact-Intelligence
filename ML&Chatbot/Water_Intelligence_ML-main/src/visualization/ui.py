"""Shared UI: theme (dark blue + gold + glass cards from the design references), i18n, chart helpers."""
from __future__ import annotations
import base64
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from src.config import ASSETS, NAVY, BLUE, LIGHT_BLUE, GOLD
from src.dashboard import theme as T

PALETTE = T.SERIES   # teal, gold, cyan, green, navy, sky, dark gold (sampled from the dashboard images)

def tr(key: str) -> str:
    return key


def _b64(path) -> str:
    return base64.b64encode(open(path, "rb").read()).decode()


def inject_css():
    st.markdown(f"""
<style>
html, body, [class*="css"], .stApp, button, input, textarea, select {{ font-family: {T.FONT}; }}
.stApp {{ background: linear-gradient(170deg,{T.SKY} 0%,#EAF4FC 45%,{T.SKY_DEEP} 130%); color:{T.NAVY_TEXT}; }}
[data-testid="stSidebar"] {{ background: linear-gradient(180deg,{T.NAVY_DEEP} 0%,#034A7D 100%); }}
[data-testid="stSidebar"] * {{ color: #F2F8FD !important; }}
[data-testid="stSidebar"] a[aria-current="page"], [data-testid="stSidebar"] [data-testid="stSidebarNavLink"][aria-current="page"] {{
   background: linear-gradient(90deg,#C98A1E,{GOLD},#F0C068); border-radius: 999px; }}
[data-testid="stSidebar"] a[aria-current="page"] * {{ color: {T.NAVY_TEXT} !important; font-weight: 700; }}
h1 {{ font-size:2rem; font-weight:700; }} h2 {{ font-size:1.5rem; font-weight:700; }} h3 {{ font-size:1.2rem; font-weight:600; }}
h1,h2,h3,h4 {{ color: {NAVY}; font-family: {T.FONT}; }}
.stTabs [aria-selected="true"] {{ color:{T.GOLD_DARK}; }} .stTabs [data-baseweb="tab-highlight"] {{ background-color:{GOLD}; }}
.glass {{ background: rgba(255,255,255,.62); backdrop-filter: blur(10px); border: 1px solid rgba(255,255,255,.9);
   border-radius: 18px; padding: 16px 20px; box-shadow: 0 4px 16px rgba(10,65,105,.12); margin-bottom: 12px; }}
.kpi {{ text-align:center; }} .kpi .v {{ font-size: 1.9rem; font-weight: 800; color: {T.NAVY_TEXT}; }}
.kpi .l {{ font-size:.85rem; color:{T.GOLD_DARK}; font-weight:600; }} .kpi .s {{ font-size:.72rem; color:#7a8da0; }}
.kpi {{ border-top: 4px solid {GOLD}; }}
.banner {{ border-radius: 18px; padding: 22px 28px; color: white; margin-bottom: 14px;
   background-image: linear-gradient(90deg, rgba(10,65,105,.94), rgba(10,65,105,.50)), url('data:image/jpeg;base64,{_b64(ASSETS/'banner.jpg')}');
   background-size: cover; background-position: center; }}
.banner h1 {{ color: white; margin:0; font-size: 2rem; }} .banner h1 span {{ color: {GOLD}; }}
.banner p {{ margin: 4px 0 0 0; color:#dbe7f3; }}
.warn {{ background: rgba(212,166,58,.15); border-left: 5px solid {GOLD}; border-radius: 10px; padding: 10px 14px; margin: 8px 0; color:#4b3a07; }}
.tag {{ display:inline-block; padding:2px 10px; border-radius: 999px; font-size:.75rem; font-weight:700; margin-right:6px; }}
.tag-actual {{ background:#DCEBFA; color:{NAVY}; }} .tag-pred {{ background:#FBEFCF; color:#6b4c00; }} .tag-scn {{ background:#F3DDD6; color:#7a2a12; }}
</style>""", unsafe_allow_html=True)


def banner(title: str, subtitle: str):
    st.markdown(f'<div class="banner"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def kpi(col, label, value, sub=""):
    col.markdown(f'<div class="glass kpi"><div class="v">{value}</div><div class="l">{label}</div><div class="s">{sub}</div></div>',
                 unsafe_allow_html=True)


def warn(text: str):
    st.markdown(f'<div class="warn">⚠️ {text}</div>', unsafe_allow_html=True)


def tag(kind: str) -> str:
    return {"actual": '<span class="tag tag-actual">HISTORICAL ACTUAL</span>',
            "pred": '<span class="tag tag-pred">MODEL PREDICTION</span>',
            "scn": '<span class="tag tag-scn">HYPOTHETICAL SCENARIO</span>'}[kind]


def style_fig(fig: go.Figure, title: str | None = None, height: int = 380) -> go.Figure:
    fig.update_layout(title=title, height=height, template="plotly_white", colorway=PALETTE,
                      paper_bgcolor="rgba(255,255,255,0.55)", plot_bgcolor="rgba(255,255,255,0.0)",
                      font=dict(color=T.NAVY_TEXT, family=T.FONT), margin=dict(l=20, r=20, t=50 if title else 20, b=20),
                      legend=dict(orientation="h", y=-0.2))
    return fig


def setup_page(title_key: str, subtitle: str):
    inject_css()
    banner(tr(title_key), subtitle)


def sidebar_controls():
    with st.sidebar:
        st.markdown(f"### 💧 Egypt Water Intelligence")
        st.caption("Data: 2000-2023 · FAO, FAOSTAT, Ember, EIA, ERA5, World Bank")
