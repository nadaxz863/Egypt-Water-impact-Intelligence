import plotly.express as px
import streamlit as st
from src.visualization.ui import setup_page, kpi, warn, style_fig, tag
from src.visualization.data_cache import table, meta
from src.database.datastore import data_source_status

setup_page("Overview", "Water impact on agriculture, electricity, climate and the economy in Egypt, 2000-2023")
m = table("annual_master").set_index("year")
st.markdown("""<div class="glass">This project studies how water resources relate to <b>agriculture, electricity and energy, climate and the economy</b>
in Egypt using the project's own cleaned datasets. It combines historical analysis, honestly validated forecasting models,
hypothetical scenario simulation and a Gemini chatbot grounded in the data.</div>""", unsafe_allow_html=True)

c = st.columns(5)
kpi(c[0], "Water stress (SDG 6.4.2)", f"{m.loc[2023,'water_stress_pct']:.1f}%", "2023 · estimated, flat since 2017")
kpi(c[1], "Electricity generation", f"{m.loc[2023,'total_twh']:.0f} TWh", "2023 · Ember")
kpi(c[2], "Renewable share", f"{m.loc[2023,'renewable_share_pct']:.1f}%", "2023 · hydro+solar+wind+bio")
kpi(c[3], "Renewable water / person", f"{m.loc[2023,'trwr_per_capita_m3']:.0f} m³", "2023 · FAO")
kpi(c[4], "Mean temperature", f"{m.loc[2023,'t2m_celsius']:.1f} °C", "2023 · ERA5")

l, r = st.columns(2)
with l:
    st.markdown("#### Renewable water per capita")
    st.markdown(tag("actual"), unsafe_allow_html=True)
    fig = px.line(m.reset_index(), x="year", y="trwr_per_capita_m3", markers=True)
    st.plotly_chart(style_fig(fig, height=300), width="stretch")
with r:
    st.markdown("#### Electricity generation by source (TWh)")
    st.markdown(tag("actual"), unsafe_allow_html=True)
    e = table("electricity_sources")
    fig = px.area(e.melt(id_vars="year", value_vars=["Gas", "Hydro", "Solar", "Wind", "Coal", "Bioenergy", "Other fossil"]),
                  x="year", y="value", color="variable")
    st.plotly_chart(style_fig(fig, height=300), width="stretch")

st.markdown("### Dataset coverage")
cat = table("catalog")
cov = cat.groupby("dataset").agg(indicators=("indicator", "nunique"), first_year=("year_min", "min"),
                                  last_year=("year_max", "max"), static_indicators=("static_value", "sum")).reset_index()
st.dataframe(cov, width="stretch", hide_index=True)
warn("<b>Data quality:</b> FAO water withdrawals are <i>imputed</i> (interpolated or carried forward) in 2001-2009 and 2018-2023; only 2000 and "
     "2010-2017 are official. Many AQUASTAT indicators are constant across years. Historical charts therefore show trends, "
     "but relationships between water and other sectors must be read with caution.")
md = meta()
st.markdown("### Model status (held-out 2021-2023 test)")
rows = [("Crop yield", md["yield"]), ("Crop production", md["production"]),
        ("Electricity - total", md["electricity"]["total"]), ("Electricity - hydro", md["electricity"]["hydro"])]
st.table({"Task": [n for n, _ in rows], "Declared model": [d["selected"] for _, d in rows],
          "ML adopted?": ["Yes" if d["ml_adopted"] else "No (baseline wins)" for _, d in rows]})
st.caption("Irrigation demand: constant in the data, so no ML. Water stress: derived and mostly imputed, so forecasting is not validated.")
s = data_source_status()
st.caption(f"Data source: {s['message']}")
