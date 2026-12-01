import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.visualization.ui import setup_page, warn, style_fig, tag, PALETTE
from src.visualization.data_cache import table, indicators, meta

setup_page("Water Analysis", "Availability, withdrawals, water stress and irrigation (FAO AQUASTAT)")
m = table("annual_master")
w = indicators(); w = w[w["dataset"] == "water"]
warn("Withdrawals are official only in 2000 and 2010-2017 (FAO symbol A). Other years are imputed. Points marked with a diamond are official.")

t1, t2, t3, t4 = st.tabs(["Availability", "Withdrawals", "Water stress", "Irrigation"])
with t1:
    st.markdown(tag("actual"), unsafe_allow_html=True)
    fig = px.line(m, x="year", y="trwr_per_capita_m3", markers=True, labels={"trwr_per_capita_m3": "m³ per person per year"})
    st.plotly_chart(style_fig(fig, "Total renewable water resources per capita"), width="stretch")
    st.info("Total renewable water resources are a constant 57.5 BCM/year in the data, so the per-capita decline is caused by population growth only.")
with t2:
    st.markdown(tag("actual"), unsafe_allow_html=True)
    cols = {"agri_withdrawal_bcm": "Agriculture", "municipal_withdrawal_bcm": "Municipal", "industrial_withdrawal_bcm": "Industrial"}
    fig = go.Figure()
    for c, n in cols.items():
        fig.add_trace(go.Scatter(x=m["year"], y=m[c], name=n, stackgroup="one", mode="lines"))
    fig.add_trace(go.Scatter(x=m["year"], y=m["total_withdrawal_bcm"], name="Total (source value)", mode="lines+markers",
                             line=dict(dash="dot", color="#0A4169")))
    st.plotly_chart(style_fig(fig, "Water withdrawal by sector (10^9 m³/year)"), width="stretch")
    st.caption("Stacked sectors may differ slightly from the source 'Total withdrawal' because they are reported separately.")
with t3:
    st.markdown(tag("actual"), unsafe_allow_html=True)
    fig = go.Figure(go.Scatter(x=m["year"], y=m["water_stress_pct"], mode="lines", name="Water stress", line=dict(color="#08799A")))
    off = m[m["water_withdrawal_official"] == True]
    fig.add_trace(go.Scatter(x=off["year"], y=off["water_stress_pct"], mode="markers", name="Year with official withdrawal data",
                             marker=dict(symbol="diamond", size=11, color="#E2A33D")))
    fig.add_hline(y=100, line_dash="dash", annotation_text="100% = all available resources used")
    st.plotly_chart(style_fig(fig, "SDG 6.4.2 Water stress (%)"), width="stretch")
    ws = meta()["water_stress"]
    st.markdown(f"**Why no forecast?** {ws['finding']}")
    st.markdown(f"**Decision:** {ws['decision']}")
    st.caption(f"Forecast attempt on official years 2010-2017 ({ws['forecast_attempt']['transitions']} transitions): persistence MAE "
               f"{ws['forecast_attempt']['persistence_MAE_pct_points']:.2f} pp, linear trend MAE {ws['forecast_attempt']['linear_trend_MAE_pct_points']:.2f} pp. Too few real points to validate.")
with t4:
    st.markdown(tag("actual"), unsafe_allow_html=True)
    opts = ["Irrigated cropping intensity", "Total harvested irrigated crop area (full control irrigation)",
            "Area equipped for irrigation: actually irrigated", "Irrigation water requirement", "Agricultural water withdrawal"]
    sel = st.selectbox("Indicator", opts)
    d = w[w["indicator"] == sel]
    fig = px.line(d, x="year", y="value", markers=True, labels={"value": d["unit"].iloc[0]})
    st.plotly_chart(style_fig(fig, sel), width="stretch")
    ir = meta()["irrigation_demand"]
    st.markdown(f"**Model 3 (irrigation demand):** {ir['decision']}")
    with st.expander("Browse any water indicator"):
        name = st.selectbox("Water indicator", sorted(w["indicator"].unique()), key="wi")
        d = w[w["indicator"] == name]
        st.plotly_chart(style_fig(px.line(d, x="year", y="value", markers=True), name), width="stretch")
        st.dataframe(d[["year", "value", "unit", "quality_note"]], hide_index=True, width="stretch")
