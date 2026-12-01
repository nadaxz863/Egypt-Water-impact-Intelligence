import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from src.visualization.ui import setup_page, warn, style_fig, tag
from src.visualization.data_cache import table
from src.scenarios import engine as S

setup_page("Scenario Analysis", "Hypothetical what-if simulations on the trained models")
st.markdown(tag("scn"), unsafe_allow_html=True)
warn(S.DISCLAIMER)
target = st.selectbox("Target", ["yield", "production", "electricity_total", "electricity_hydro"])
crop = None
if target in ("yield", "production"):
    crops = sorted(table("agriculture")["crop"].unique())
    crop = st.selectbox("Crop", crops, index=crops.index("Wheat") if "Wheat" in crops else 0)

tab1, tab2, tab3 = st.tabs(["Preset scenarios", "Custom scenario", "Water stress & irrigation (arithmetic)"])
def show(df: pd.DataFrame):
    out = df[["scenario", "baseline", "scenario_value", "abs_diff", "pct_diff", "unit"]].copy()
    st.dataframe(out.round(3), hide_index=True, width="stretch")
    fig = go.Figure(go.Bar(x=df["scenario"], y=df["pct_diff"], marker_color=["#7FC2E3" if v >= 0 else "#E2A33D" for v in df["pct_diff"]]))
    st.plotly_chart(style_fig(fig, "Change vs baseline (%)"), width="stretch")
    for _, r in df.iterrows():
        for w in r["warnings"]:
            warn(f"<b>{r['scenario']}</b>: {w}")
    st.caption(df["reliability_note"].iloc[0])
    if df["pct_diff"].abs().max() < 0.5:
        st.info("The trained model barely reacts to these inputs (changes under 0.5%). That is a finding: the data contain little usable signal linking last year's water/climate values to this target. It does NOT prove water has no effect in reality.")
with tab1:
    show(S.run_presets(target, crop))
with tab2:
    c = st.columns(5)
    w = c[0].slider("Water availability %", -30, 30, 0); a = c[1].slider("Agri withdrawal %", -30, 30, 0)
    r_ = c[2].slider("Rainfall %", -40, 40, 0); t = c[3].slider("Temperature °C", -3.0, 5.0, 0.0, 0.5)
    sm = c[4].slider("Soil moisture %", -30, 30, 0)
    ov = S.custom_overrides(w, a, r_, t, sm)
    res = S.run_target(target, ov, crop, "Custom")
    st.metric(f"{res['target']} {res['forecast_year']} ({res['unit']})", f"{res['scenario_value']:,.2f}", f"{res['pct_diff']:+.2f}% vs baseline {res['baseline']:,.2f}")
    for wmsg in res["warnings"]:
        warn(wmsg)
    st.caption(res["reliability_note"])
with tab3:
    c = st.columns(3)
    wa = c[0].slider("Water availability %", -30, 30, -10, key="wa"); wd = c[1].slider("Withdrawal %", -30, 30, 0, key="wd")
    ia = c[2].slider("Irrigated area %", -30, 30, 0, key="ia")
    ws = S.water_stress_whatif(wa, wd)
    st.metric("Water stress (%)", f"{ws['scenario_stress_pct']:.1f}", f"{ws['abs_diff']:+.1f} pp vs {ws['baseline_stress_pct']:.1f} ({ws['baseline_year']})")
    st.caption(ws["method"] + ". " + ws["caveat"])
    ir = S.irrigation_whatif(ia)
    st.metric("Irrigation requirement (BCM/yr)", f"{ir['scenario_bcm']:.2f}", f"{ir['abs_diff']:+.2f} vs {ir['baseline_bcm']:.2f}")
    st.caption(ir["method"] + ". " + ir["caveat"])
