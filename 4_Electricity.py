import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.visualization.ui import setup_page, warn, style_fig, tag
from src.visualization.data_cache import table, test_predictions, meta, indicators
from src.models import registry as R

setup_page("Electricity", "Generation by source, hydropower and renewable share (Ember, EIA)")
e = table("electricity_sources")
src_cols = ["Gas", "Hydro", "Solar", "Wind", "Coal", "Bioenergy", "Other fossil"]
st.markdown(tag("actual"), unsafe_allow_html=True)
long = e.melt(id_vars="year", value_vars=src_cols, var_name="source", value_name="TWh")
st.plotly_chart(style_fig(px.area(long, x="year", y="TWh", color="source"), "Generation by source (TWh)"), width="stretch")
c1, c2 = st.columns(2)
with c1:
    st.plotly_chart(style_fig(px.line(e, x="year", y="Hydro", markers=True, labels={"Hydro": "TWh"}), "Hydropower generation (TWh)", 320), width="stretch")
with c2:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=e["year"], y=e["renewable_share_pct"], name="Renewable share", mode="lines+markers"))
    fig.add_trace(go.Scatter(x=e["year"], y=e["hydro_share_pct"], name="Hydro share", mode="lines"))
    st.plotly_chart(style_fig(fig, "Renewable energy share (%)", 320), width="stretch")
st.caption("Renewable share (%) = (Hydro + Solar + Wind + Bioenergy) / Total generation x 100. The 7 source categories sum to the total within 0.01 TWh in every year, so they are mutually exclusive and complete.")
with st.expander("Cross-check with EIA file (units corrected)"):
    x = indicators(); x = x[(x["dataset"] == "electricity_export") & (x["indicator"] == "Generation (generation)")]
    fig = go.Figure(go.Scatter(x=x["year"], y=x["value"], name="EIA total (TWh)"))
    fig.add_trace(go.Scatter(x=e["year"], y=e["total_twh"], name="Ember total (TWh)"))
    st.plotly_chart(style_fig(fig, "EIA vs Ember total generation"), width="stretch")
    warn("The EIA file labels generation as 'billion kWh' but values are 1000x too large (really million kWh). They were divided by 1000; the corrected series is within about 2-7% of Ember.")

st.markdown("### Forecast for 2024")
st.markdown(tag("pred"), unsafe_allow_html=True)
md = meta()["electricity"]
cc = st.columns(2)
for col, t in zip(cc, ["total", "hydro"]):
    r = R.predict_electricity(t, "selected")
    col.metric(f"{t.title()} generation 2024 (TWh)", f"{r['prediction']:.2f}", f"{(r['prediction']/r['last_actual_value']-1)*100:+.1f}% vs 2023 actual")
    col.caption(f"Model: {r['model']}. {md[t]['selection_note']}")
warn(md["total"]["caveat"])
tp = test_predictions(); tp = tp[tp["task"].str.startswith("electricity")]
tgt = st.radio("Test chart", ["total", "hydro"], horizontal=True)
t = tp[tp["task"] == f"electricity_{tgt}"]
col = "total_twh" if tgt == "total" else "Hydro"
fig = go.Figure(go.Scatter(x=e["year"], y=e[col], name="Actual", mode="lines+markers"))
for m_, g in t.groupby("model"):
    fig.add_trace(go.Scatter(x=g["year"], y=g["pred"], name=m_, mode="markers+lines", line=dict(dash="dot")))
st.plotly_chart(style_fig(fig, f"{tgt.title()} generation: actual vs out-of-sample predictions (2021-2023)"), width="stretch")
