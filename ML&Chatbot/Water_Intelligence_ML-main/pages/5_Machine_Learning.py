import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.visualization.ui import setup_page, warn, style_fig, tag
from src.visualization.data_cache import meta, test_predictions, importance, table
from src.models import registry as R

setup_page("Machine Learning", "Chronological evaluation against baselines. A model is used only if it earns it.")
md = meta()
task = st.selectbox("Model", ["Crop yield", "Crop production", "Electricity - total", "Electricity - hydro",
                              "Agricultural water demand (analysis)", "Water stress (analysis)"])
key = {"Crop yield": "yield", "Crop production": "production", "Electricity - total": "electricity_total", "Electricity - hydro": "electricity_hydro"}.get(task)

if key is None:
    d = md["irrigation_demand"] if task.startswith("Agri") else md["water_stress"]
    st.markdown(f"### {d['target']}")
    st.error(d["decision"])
    if "finding" in d:
        st.write(d["finding"])
    st.json(d)
    st.stop()

s = R.model_summary(key)
st.markdown(f"### Declared model: `{s['selected']}`")
(st.success if s["ml_adopted"] else st.warning)(s["selection_note"])
if "caveat" in s:
    warn(s["caveat"])
c = pd.DataFrame(s["candidates_test_metrics"])
c = c.rename(columns={"wf_log_rmse": "walk-forward log-RMSE (selection 2012-2020)", "test_MAE": "test MAE", "test_RMSE": "test RMSE",
                      "test_R2": "test R²", "test_MAPE_pct": "test MAPE %"})
st.markdown("**All candidates** (test = refit on years ≤ 2020, scored once on 2021-2023). Baselines: persistence = last year's value; mean3 = 3-year mean; drift = constant growth.")
st.dataframe(c.round(4), hide_index=True, width="stretch")
st.caption("Selection uses the walk-forward column only; the test years confirm. R² is hidden when fewer than 5 test points exist. "
           "An ML model must beat the best baseline by ≥3% in BOTH selection and test.")
if key in ("yield", "production"):
    u = s["unseen_crop_check"]
    st.markdown("#### Known crops vs previously unseen crops")
    st.write("**Known crops** (main evaluation): the model has seen each crop's earlier years and its own history features. "
             "**Unseen crops** (below): whole crops are held out of training (no crop id), trained on other crops ≤2017, tested on 2018-2023. "
             "Forecasting a crop with no history is much harder; here lag features still carry the crop's own recent values.")
    st.table(pd.DataFrame({"": ["ML (held-out crops)", "Persistence (held-out crops)"],
                           "MAE": [u["model"]["MAE"], u["persistence"]["MAE"]], "MAPE %": [u["model"]["MAPE_pct"], u["persistence"]["MAPE_pct"]],
                           "log-RMSE": [u["model"]["log_rmse"], u["persistence"]["log_rmse"]]}).round(3))
    if key == "production":
        st.markdown("#### Derived production = predicted yield × harvested area / 1000")
        st.json(s["derived_from_yield"])
        st.caption("Using the true harvested area is an optimistic upper bound (area is not known in advance). It shows that area explains most production variation.")

st.markdown("#### Actual vs predicted (held-out test years 2021-2023)")
tp = test_predictions(); tp = tp[tp["task"] == key]
if key in ("yield", "production"):
    crop = st.selectbox("Crop", sorted(tp["crop"].unique()), index=sorted(tp["crop"].unique()).index("Wheat") if "Wheat" in set(tp["crop"]) else 0)
    tp = tp[tp["crop"] == crop]
fig = go.Figure(go.Scatter(x=tp["year"], y=tp["actual"], name="Actual", mode="markers+lines", line=dict(color="#0A4169", width=3)))
for m_, g in tp.groupby("model"):
    fig.add_trace(go.Scatter(x=g["year"], y=g["pred"], name=m_, mode="markers+lines", line=dict(dash="dot")))
st.plotly_chart(style_fig(fig), width="stretch")

st.markdown("#### Feature importance")
imp = importance("permutation")
shp = importance("shap")
names = [m_ for m_ in imp["model"].unique() if m_.startswith(key)]
if names:
    mn = st.selectbox("Model artifact", names)
    d = imp[imp["model"] == mn].head(12)
    st.plotly_chart(style_fig(px.bar(d, x="importance", y="feature", orientation="h", error_x="std"), "Permutation importance on test years (increase in error)"), width="stretch")
    if shp is not None and (shp["model"] == mn).any():
        d = shp[shp["model"] == mn].head(12)
        st.plotly_chart(style_fig(px.bar(d, x="mean_abs_shap", y="feature", orientation="h"), "Mean |SHAP| (tree models, test years)"), width="stretch")
    else:
        st.caption("SHAP is shown only for tree-based artifacts.")
    st.caption("Feature names: *_mom1 = last year's log change; *_dev3 = deviation from 3-year mean; *_lag1 = previous-year value. Low importance for water/climate features means the model found little usable signal in them.")

st.markdown("#### Make a prediction (2024)")
st.markdown(tag("pred"), unsafe_allow_html=True)
role = st.radio("Model role", list(md[key]["artifacts"] if key in ("yield", "production") else md["electricity"][key.split("_")[1]]["artifacts"]), horizontal=True)
try:
    if key in ("yield", "production"):
        cr = st.selectbox("Crop for prediction", sorted(table("agriculture")["crop"].unique()), key="pc")
        r = R.predict_crop(key, cr, role)
    else:
        r = R.predict_electricity(key.split("_")[1], role)
    st.metric(f"Forecast {r['forecast_year']} ({r['unit']})", f"{r['prediction']:,.2f}", f"{(r['prediction']/r['last_actual_value']-1)*100:+.1f}% vs {r['last_actual_year']} actual")
    st.caption(f"Model: {r['model']} ({r['model_type']}). Role '{role}' is {'the declared model' if role=='selected' else 'NOT validated as better than the baseline'}.")
except Exception as e:
    st.warning(str(e))
