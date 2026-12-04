"""Streamlit rendering of the Power BI dashboards: header, internal left navigation, KPI cards, chart cards, slicer."""
from __future__ import annotations
import base64
import streamlit as st
from src.config import ASSETS
from . import theme as T
from . import figures as F
from .data import build_annual, YEARS
from .metrics import kpis, resolve_year

ICON = {"overview": "🏠", "water": "💧", "agriculture": "🌿", "energy": "⚡", "climate": "⛅", "economy": "📈", "trade": "🤝"}
KPI_ICON = {"overview": None, "water": "💧", "agriculture": "🌿", "energy": "⚡", "climate": "⛅", "economy": "📈", "trade": "🤝"}
OV_ICONS = ["💧", "🌿", "⚡", "⛅", "📈"]

# dashboard -> rows of cards; a card = (title, icon, [(figure_fn, width_weight, subtitle)])
LAYOUT = {
    "overview": [
        [("Water Resources Overview", "💧", [(F.ov_withdrawal, 1, "Withdrawal by sector (10^9 m3/yr)")]),
         ("Impact on Agriculture", "🌿", [(F.ov_agri_vs_water, 1, "Agriculture vs water: withdrawal and crop output")])],
        [("Energy & Climate Trends", "⚡", [(F.ov_electricity, 1, "Electricity generation")]),
         ("Economic & Trade Insights", "🤝", [(F.ov_gdp_vs_water, 1, "GDP vs water withdrawal")])]],
    "water": [
        [("Renewable Water Resources vs Water Withdrawal", "💧", [(F.wa_renewable_vs_withdrawal, 3, ""), (F.wa_sector_donut, 2, "Sectoral Water Withdrawal Share")]),
         ("Agricultural Water Withdrawal vs Water Productivity", "💧", [(F.wa_agri_vs_productivity, 1, "")])],
        [("Electricity & Temperature vs Water Stress", "💧", [(F.wa_elec_vs_stress, 1, "Electricity generation vs water stress"), (F.wa_temp_vs_stress, 1, "Temperature Change vs Water Stress")]),
         ("Economic Water Use Efficiency", "💧", [(F.wa_efficiency, 1, "")])]],
    "agriculture": [
        [("Output vs Farm Water", "🌿", [(F.ag_output_vs_water, 1, "")]), ("Water Used in Farming", "🌿", [(F.ag_water_used, 1, "")])],
        [("Wheat Supply vs Farm Water", "🌿", [(F.ag_wheat_supply, 1, "")]), ("Top 5 Irrigated Crops", "🌿", [(F.ag_top_crops, 1, "")])]],
    "energy": [
        [("Electricity vs Hydropower", "⚡", [(F.en_hydro_vs_generation, 1, "")]), ("Where Electricity Comes From", "⚡", [(F.en_sources, 1, "")])],
        [("Who Uses the Water", "⚡", [(F.en_who_uses, 1, "")]), ("Power Up, Water per Person Down", "⚡", [(F.en_power_vs_water, 1, "")])]],
    "climate": [
        [("Temperature vs Water Stress", "⛅", [(F.cl_temp_vs_stress, 1, "")]), ("Annual Temperature Anomaly", "⛅", [(F.cl_anomaly, 1, "")])],
        [("Heat vs Farm Water Use", "⛅", [(F.cl_heat_vs_farm, 1, "")]), ("Warming Since 2000", "⛅", [(F.cl_warming, 1, "")])]],
    "economy": [
        [("Economic Growth vs Water Withdrawal", "📈", [(F.ec_growth_vs_water, 1, "")]), ("GDP per Capita vs Withdrawal", "📈", [(F.ec_gdp_pc, 1, "")])],
        [("Which Economic Indicators Move With Water Use?", "📈", [(F.ec_treemap, 1, "")]), ("Who Uses the Water vs Who Earns the GDP (%)", "📈", [(F.ec_share_use_vs_gdp, 1, "")])]],
    "trade": [
        [("Exports vs Imports and Trade Balance", "🤝", [(F.tr_exports_imports, 1, "")]), ("Wheat Imports, Local Wheat and Farm Water Use", "🤝", [(F.tr_wheat_vs_water, 1, "")])],
        [("Wheat Imports vs Water Stress", "🤝", [(F.tr_wheat_vs_stress, 1, "")]), ("Which Trade Indicators Move With Farm Water Use?", "🤝", [(F.tr_pie, 1, "")])]],
}
KPI_ICONS_BY_DASH = {"overview": OV_ICONS, "water": ["💧"] * 5, "agriculture": ["🌿"] * 5, "energy": ["⚡"] * 5,
                     "climate": ["⛅"] * 5, "economy": ["📈"] * 5, "trade": ["🤝"] * 5}
CLICKABLE = {F.ov_withdrawal, F.wa_agri_vs_productivity, F.ag_water_used, F.en_who_uses, F.cl_temp_vs_stress, F.ec_gdp_pc,
             F.tr_wheat_vs_stress, F.en_power_vs_water, F.ag_wheat_supply, F.wa_efficiency}


@st.cache_data(show_spinner=False)
def annual():
    return build_annual()


def _b64(p):
    return base64.b64encode(open(p, "rb").read()).decode()


def css():
    banner = _b64(ASSETS / "banner.jpg")
    st.markdown(f"""
<style>
.pbi-header {{ border-radius:16px; padding:18px 26px; min-height:96px; color:white; display:flex; align-items:center; gap:18px;
  background-image: linear-gradient(90deg, {T.NAVY_DEEP} 0%, rgba(10,65,105,.78) 45%, rgba(10,65,105,.15) 100%), url('data:image/jpeg;base64,{banner}');
  background-size:cover; background-position:center; border:1px solid rgba(255,255,255,.5); }}
.pbi-header .logo {{ width:54px; height:54px; border-radius:50%; background:radial-gradient(circle at 35% 30%, #7FD9F0, {T.BLUE}); display:flex; align-items:center; justify-content:center; font-size:1.6rem; }}
.pbi-header .bar {{ width:3px; height:58px; background:{T.GOLD}; border-radius:2px; }}
.pbi-header h1 {{ margin:0; color:white; font-size:2rem; line-height:1.05; font-weight:700; }}
.pbi-header h1 span {{ color:{T.GOLD}; font-size:1.45rem; display:block; font-weight:600; }}
.st-key-pbi_nav {{ background:linear-gradient(180deg,{T.NAVY_DEEP},#034A7D); border-radius:16px; padding:14px 10px; }}
.st-key-pbi_nav button {{ width:100%; justify-content:flex-start; border:none; background:transparent; color:white; font-weight:500;
  font-size:1rem; border-radius:999px; padding:.55rem .9rem; box-shadow:none; }}
.st-key-pbi_nav button:hover {{ background:rgba(255,255,255,.12); color:white; border:none; }}
.st-key-pbi_nav button p {{ color:white; text-align:left; width:100%; }}
.st-key-pbi_nav button[kind="primary"] {{ background:linear-gradient(90deg,#C98A1E,{T.GOLD},#F0C068); color:{T.NAVY_TEXT}; font-weight:700; }}
.st-key-pbi_nav button[kind="primary"] p {{ color:{T.NAVY_TEXT}; }}
.pbi-kpi {{ background:linear-gradient(180deg,rgba(255,255,255,.88),rgba(184,225,251,.75)); border:1px solid rgba(255,255,255,.95);
  border-radius:16px; padding:12px 14px; display:flex; gap:12px; align-items:center; box-shadow:0 3px 12px rgba(10,65,105,.12); min-height:104px; }}
.pbi-kpi .ic {{ width:46px; height:46px; flex:0 0 46px; border-radius:50%; display:flex; align-items:center; justify-content:center; font-size:1.4rem;
  background:radial-gradient(circle at 35% 30%, #4FB3E8, {T.NAVY_DEEP}); }}
.pbi-kpi .sep {{ width:2px; align-self:stretch; background:{T.BLUE}; opacity:.7; border-radius:2px; }}
.pbi-kpi .t {{ color:{T.GOLD_DARK}; font-weight:600; font-size:.92rem; line-height:1.15; }}
.pbi-kpi .v {{ color:{T.NAVY_TEXT}; font-weight:800; font-size:1.75rem; line-height:1.15; }}
.pbi-kpi .u {{ color:#3d6b8a; font-size:.74rem; }}
[class*="st-key-pbi_card"] {{ background:linear-gradient(180deg,rgba(255,255,255,.80),rgba(184,225,251,.55)); border:1px solid rgba(255,255,255,.95)!important;
  border-radius:18px!important; box-shadow:0 4px 16px rgba(10,65,105,.12); padding:6px 10px; }}
.pbi-ct {{ display:flex; align-items:center; gap:10px; margin:2px 0 0 0; }}
.pbi-ct .ic {{ width:34px; height:34px; border-radius:50%; display:flex; align-items:center; justify-content:center; background:radial-gradient(circle at 35% 30%, #4FB3E8, {T.NAVY_DEEP}); font-size:1rem; }}
.pbi-ct .tt {{ color:{T.GOLD_DARK}; font-weight:700; font-size:1.05rem; flex:1; text-align:center; }}
.pbi-sub {{ text-align:center; color:#0b6a92; font-weight:600; font-size:.82rem; margin:0; }}
</style>""", unsafe_allow_html=True)


def header():
    st.markdown('<div class="pbi-header"><div class="logo">💧</div><div class="bar"></div>'
                '<h1>Egypt Water<span>Impact &amp; Intelligence</span></h1></div>', unsafe_allow_html=True)


def _nav_set(k):
    st.session_state["pbi_dash"] = k


def nav():
    cur = st.session_state.get("pbi_dash", "overview")
    with st.container(key="pbi_nav"):
        for key, label, icon in T.NAV:
            st.button(f"{icon}  {label}", key=f"pbi_nav_{key}", type="primary" if key == cur else "secondary",
                      on_click=_nav_set, args=(key,), width="stretch")


def kpi_row(a, dash, year):
    items = kpis(a, dash, year)
    icons = KPI_ICONS_BY_DASH[dash]
    for col, k, ic in zip(st.columns(5), items, icons):
        col.markdown(f'<div class="pbi-kpi"><div class="ic">{ic}</div><div class="sep"></div><div><div class="t">{k.label}</div>'
                     f'<div class="v">{k.text}</div><div class="u">{k.unit}</div></div></div>', unsafe_allow_html=True)


def _selected_year_from_event(ev):
    try:
        pts = ev.selection.points
    except Exception:
        return None
    for p in pts or []:
        x = p.get("x")
        try:
            xi = int(float(x))
        except (TypeError, ValueError):
            continue
        if 2000 <= xi <= 2023:
            return xi
    return None


def chart_card(a, dash, ri, ci, title, icon, parts, sel):
    with st.container(border=True, key=f"pbi_card_{dash}_{ri}_{ci}"):
        st.markdown(f'<div class="pbi-ct"><div class="ic">{icon}</div><div class="tt">{title}</div></div>', unsafe_allow_html=True)
        cols = st.columns([w for _, w, _ in parts]) if len(parts) > 1 else [st.container()]
        for pi, ((fn, _, sub), col) in enumerate(zip(parts, cols)):
            with col:
                if sub:
                    st.markdown(f'<p class="pbi-sub">{sub}</p>', unsafe_allow_html=True)
                key = f"pbi_ch_{dash}_{ri}_{ci}_{pi}"
                fig = fn(a, sel)
                if fn in CLICKABLE:
                    ev = st.plotly_chart(fig, width="stretch", key=key, on_select="rerun", selection_mode="points")
                    yr = _selected_year_from_event(ev)
                    sig = (yr, key)
                    if yr is not None and st.session_state.get("pbi_last_click") != sig:
                        st.session_state["pbi_last_click"] = sig
                        st.session_state["pbi_pending_year"] = yr
                        st.rerun()
                else:
                    st.plotly_chart(fig, width="stretch", key=key)


def render():
    # apply a chart click (cross-filter) BEFORE the slicer widget is created
    if "pbi_pending_year" in st.session_state:
        st.session_state["pbi_year"] = st.session_state.pop("pbi_pending_year")
    st.session_state.setdefault("pbi_dash", "overview")
    st.session_state.setdefault("pbi_year", "All")
    css()
    a = annual()
    top_l, top_r = st.columns([6, 1.2])
    with top_l:
        header()
    with top_r:
        st.selectbox("Year", ["All"] + YEARS, key="pbi_year", help="Slicer: KPI cards show the chosen year (All = latest, 2023); "
                     "charts highlight it. Click a bar on a chart to select its year.")
    year = st.session_state["pbi_year"]
    sel = None if year == "All" else int(year)
    st.write("")
    nav_col, main = st.columns([1.15, 7], gap="medium")
    with nav_col:
        nav()
    dash = st.session_state["pbi_dash"]
    with main:
        if dash == "ai":
            _ai_panel()
            return
        kpi_row(a, dash, year)
        for ri, row in enumerate(LAYOUT[dash]):
            for ci, ((title, icon, parts), col) in enumerate(zip(row, st.columns(2))):
                with col:
                    chart_card(a, dash, ri, ci, title, icon, parts, sel)
        if sel is not None:
            st.caption(f"Year filter: {sel}. KPI cards show {sel}; gold band marks it on the charts. Correlation visuals always use all years.")
        else:
            st.caption("Year filter: All. KPI cards show the latest year (2023), as in the Power BI report.")


def _ai_panel():
    st.markdown('<div class="glass"><h3 style="margin:0">🔲 AI &amp; Insights</h3><p>No reference screenshot was provided for this Power BI '
                'section, so no dashboard was invented for it. The AI features of this platform live on these existing pages:</p></div>',
                unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    for col, (p, lbl, ic) in zip((c1, c2, c3), [("pages/7_AI_Chatbot.py", "AI Chatbot", "🤖"),
                                                ("pages/9_Advanced_Analysis.py", "Advanced Analysis", "🔬"),
                                                ("pages/5_Machine_Learning.py", "Machine Learning", "🧠")]):
        with col:
            st.page_link(p, label=lbl, icon=ic)
