import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.visualization.ui import setup_page, warn, style_fig, tag
from src.visualization.data_cache import table, test_predictions, meta
from src.models import registry as R
from src.chatbot.tools import crop_vs_water

setup_page("Agriculture", "Crop area, yield and production (FAOSTAT) with validated forecasts")
ag = table("agriculture")
crops = sorted(ag["crop"].unique())
default = crops.index("Wheat") if "Wheat" in crops else 0
crop = st.selectbox("Crop", crops, index=default)
d = ag[ag["crop"] == crop].sort_values("year")
c1, c2, c3 = st.columns(3)
for col, (field, name, unit) in zip((c1, c2, c3), [("production_ton", "Production", "Ton"), ("yield_kg_per_feddan", "Yield", "kg/feddan"),
                                                    ("area_feddan", "Area harvested", "feddan")]):
    with col:
        st.markdown(tag("actual"), unsafe_allow_html=True)
        fig = px.line(d, x="year", y=field, markers=True, labels={field: unit})
        st.plotly_chart(style_fig(fig, f"{crop}: {name}", 300), width="stretch")

st.markdown("### Compare crops")
sel = st.multiselect("Crops (indexed: first year = 100)", crops, default=[c for c in ["Wheat", "Rice", "Maize (corn)", "Sugar cane"] if c in crops][:3])
metric = st.radio("Measure", ["yield_kg_per_feddan", "production_ton", "area_feddan"], horizontal=True)
if sel:
    x = ag[ag["crop"].isin(sel)].sort_values("year").copy()
    x["index"] = x.groupby("crop")[metric].transform(lambda s: s / s.iloc[0] * 100)
    st.plotly_chart(style_fig(px.line(x, x="year", y="index", color="crop"), "Indexed trend (first year = 100)"), width="stretch")
yr = st.slider("Top crops by production in year", 2000, 2023, 2023)
top = ag[ag["year"] == yr].nlargest(10, "production_ton")
st.plotly_chart(style_fig(px.bar(top, x="production_ton", y="crop", orientation="h"), f"Top 10 crops by production, {yr}"), width="stretch")

st.markdown("### Forecast for 2024")
st.markdown(tag("pred"), unsafe_allow_html=True)
md = meta()
cc = st.columns(2)
for col, task in zip(cc, ["yield", "production"]):
    try:
        r = R.predict_crop(task, crop, "selected")
        ch = R.predict_crop(task, crop, "challenger") if "challenger" in md[task]["artifacts"] else None
        col.metric(f"{task.title()} 2024 ({r['unit']})", f"{r['prediction']:,.0f}", f"{(r['prediction']/r['last_actual_value']-1)*100:+.1f}% vs 2023 actual")
        col.caption(f"Declared model: {r['model']}. " + md[task]["selection_note"])
        if ch:
            col.caption(f"Challenger {ch['model']}: {ch['prediction']:,.0f} (not validated as better).")
    except Exception as e:
        col.warning(str(e))

st.markdown("### Held-out test: predicted vs actual (2021-2023)")
tp = test_predictions()
tp = tp[(tp["crop"] == crop) & tp["task"].isin(["yield", "production"])]
if not tp.empty:
    task = st.radio("Task", ["yield", "production"], horizontal=True, key="agt")
    t = tp[tp["task"] == task]
    fig = go.Figure(go.Scatter(x=d["year"], y=d["yield_kg_per_feddan" if task == "yield" else "production_ton"], name="Actual", mode="lines+markers"))
    for mname, g in t.groupby("model"):
        fig.add_trace(go.Scatter(x=g["year"], y=g["pred"], name=f"Predicted: {mname}", mode="markers+lines", line=dict(dash="dot")))
    st.plotly_chart(style_fig(fig, f"{crop}: out-of-sample predictions vs actual"), width="stretch")
st.markdown("### Water relationship (association only)")
r = crop_vs_water(crop)
st.json({k: v for k, v in r.items() if k != "kind"})
warn("These are correlations on mostly imputed water data, not causal effects.")
