import plotly.express as px
import streamlit as st
from src.visualization.ui import setup_page, warn, style_fig, tag
from src.visualization.data_cache import table, indicators
from src.analysis import analytics as A

setup_page("Climate & Economy", "ERA5 climate, World Bank indicators, correlations and a transparent sustainability index")
ind = indicators()
t1, t2, t3 = st.tabs(["Explorer", "Correlations", "Sustainability index"])
with t1:
    ds = st.selectbox("Dataset", ["climate", "economic", "water", "electricity_sources", "electricity_export"])
    names = sorted(ind[ind["dataset"] == ds]["indicator"].unique())
    name = st.selectbox("Indicator", names)
    d = ind[(ind["dataset"] == ds) & (ind["indicator"] == name)]
    st.markdown(tag("actual"), unsafe_allow_html=True)
    st.plotly_chart(style_fig(px.line(d, x="year", y="value", markers=True, labels={"value": d["unit"].iloc[0]}), name), width="stretch")
    st.caption(f"Source: {d['source'].iloc[0]} · trend: {A.trend(d)}")
with t2:
    cols = {"water_stress_pct": "Water stress", "agri_withdrawal_bcm": "Agri withdrawal", "trwr_per_capita_m3": "Water per capita",
            "tp": "Rainfall (tp)", "t2m_celsius": "Temperature", "swvl1": "Soil moisture", "total_twh": "Electricity total",
            "Hydro": "Hydro", "renewable_share_pct": "Renewable share", "gdp_per_capita_usd": "GDP per capita", "food_production_index": "Food prod. index"}
    pick = st.multiselect("Variables", list(cols), default=list(cols)[:8])
    mode = st.radio("Method", ["year-to-year changes (trend removed)", "levels (inflated by shared trends)"], horizontal=True)
    if len(pick) >= 2:
        c = A.correlation(pick)
        mat = c["first_differences"] if mode.startswith("year") else c["levels"]
        mat = mat.rename(index=cols, columns=cols)
        st.plotly_chart(style_fig(px.imshow(mat, zmin=-1, zmax=1, color_continuous_scale=["#E2A33D", "#FFFFFF", "#08799A"], text_auto=".2f"), height=520), width="stretch")
        warn(c["note"] + f" (n = {c['n_years']} years)")
with t3:
    idx = A.sustainability_index()
    st.plotly_chart(style_fig(px.line(idx, x="year", y="sustainability_index", markers=True), "Sustainability index (0-100, decision support, not a prediction)"), width="stretch")
    st.markdown("**Method.** Components (direction-adjusted): " + "; ".join(l for _, l, _ in A.SUSTAINABILITY_COMPONENTS) +
                ". Each is min-max normalised over 2000-2023 to 0-100 (100 = best observed), then averaged with **equal weights**. Missing values "
                "are skipped, not imputed (see n_components: 2023 has 4 of 5 because the food production index is missing). Not a trained ML model.")
    st.dataframe(idx.round(1), hide_index=True, width="stretch")
