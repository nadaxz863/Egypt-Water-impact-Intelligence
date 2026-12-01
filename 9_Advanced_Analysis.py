"""Advanced analysis page: crop clusters + water-efficiency proxy, the 2030 water-gap projection, and year anomalies.

Everything here is built from the same project data (2000-2023); nothing is retrained and no new data is used. Each tab
states what the data can and cannot support, and the current declared ML models stay the honest comparison point.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.analysis import advanced as V
from src.config import NAVY, BLUE, LIGHT_BLUE, GOLD
from src.visualization.data_cache import crop_clusters, water_gap_projection, year_anomalies
from src.visualization.ui import setup_page, warn, kpi, style_fig, tag, tr

setup_page("Advanced Analysis",
           "Crop clusters, the 2030 water gap and unusual years - all from the same 2000-2023 data")
st.markdown(tag("actual") + tag("pred"), unsafe_allow_html=True)

clusters = crop_clusters()
projection = water_gap_projection()
anomalies = year_anomalies()

profiles = clusters["profiles"]
table = clusters["table"]
primary = projection["primary"]
flagged = anomalies["flagged"]

c = st.columns(4)
kpi(c[0], tr("Crops clustered"), f"{len(table)}", f"{len(profiles)} groups")
kpi(c[1], tr("Cluster separation"), f"{clusters['silhouette']:.2f}" if clusters["silhouette"] else "-",
    tr("silhouette score (0.2-0.5 = weak to fair)"))
kpi(c[2], tr(f"Water gap {projection['target_year']} (bcm)"), f"{primary['forecast']:.1f}",
    f"80% interval {primary['low80']:.1f} - {primary['high80']:.1f}")
kpi(c[3], tr("Unusual years"), f"{len(flagged)}", tr("shortlist for inspection"))

tab1, tab2, tab3 = st.tabs([tr("Crop clusters & water efficiency"), tr("2030 water gap"), tr("Year anomalies")])

# ------------------------------------------------------------------ tab 1: crops
with tab1:
    st.markdown("#### " + tr("What the data can and cannot say about water efficiency"))
    warn(V.PROXY_WARNING)
    st.caption(V.CAVEAT_NO_CROP_WATER)

    plot = table.copy()
    tiny = plot["area_share_pct"] < 0.01
    plot = plot[~tiny]
    plot["bubble"] = plot["production_share_pct"].clip(lower=0.05)
    fig = go.Figure()
    cluster_colours = [BLUE, GOLD, LIGHT_BLUE, "#2E8B57", "#C0562F", "#6B4C9A"]
    for i, (name, group) in enumerate(plot.groupby("cluster_name")):
        fig.add_trace(go.Scatter(
            x=group["area_share_pct"], y=group["yield_kg_feddan"], mode="markers",
            name=name, marker=dict(size=np.sqrt(group["bubble"]) * 9 + 6, color=cluster_colours[i % len(cluster_colours)],
                                   opacity=0.78, line=dict(width=1, color="white")),
            text=group["crop"], hovertemplate="%{text}<br>area share %{x:.2f}%<br>yield %{y:,.0f} kg/feddan<extra></extra>"))
    fig.update_xaxes(type="log", title=tr("Share of harvested area (%, log scale)"),
                     range=[np.log10(plot["area_share_pct"].min()) - 0.15, np.log10(plot["area_share_pct"].max()) + 0.15],
                     tickmode="array", tickvals=[0.01, 0.1, 1, 10], ticktext=["0.01%", "0.1%", "1%", "10%"])
    fig.update_yaxes(type="log", title=tr("Yield (kg per feddan, log scale)"),
                     range=[np.log10(plot["yield_kg_feddan"].min()) - 0.15, np.log10(plot["yield_kg_feddan"].max()) + 0.15],
                     tickmode="array", tickvals=[300, 1000, 3000, 10000, 30000],
                     ticktext=["300", "1,000", "3,000", "10,000", "30,000"])
    st.plotly_chart(style_fig(fig, tr("Crops: scale vs land productivity, coloured by cluster"), height=430),
                    width="stretch")
    st.caption(tr("Bubble size = share of total production. A high position means more output per feddan, which is what "
                  "the data measure - not a lower water requirement. ")
               + tr(f"{int(tiny.sum())} very small crops (under 0.01% of the area) are left out of the chart; they are in the table."))

    st.markdown("#### " + tr("Cluster profiles"))
    for _, row in profiles.iterrows():
        st.markdown(
            f"**{tr(str(row['group']))}**  \n"
            f"{int(row['n_crops'])} {tr('crops')} · {tr('median')} {row['median_yield_kg_feddan']:,.0f} "
            f"{tr('kg/feddan')} · {row['total_area_share_pct']:.1f}% {tr('of harvested area')} · "
            f"{tr('largest')}: {row['examples']}"
        )
    if clusters["silhouette"] is not None:
        st.caption(f"{clusters['note']} Silhouette {clusters['silhouette']:.2f}: the groups are real but overlap, so treat "
                   "them as a way to organise the crops, not as fixed categories.")

    st.markdown("#### " + tr("Water-efficiency proxy ranking"))
    f1, f2 = st.columns(2)
    min_area = f1.slider(tr("Minimum area share (%)"), 0.0, 2.0, 0.5, 0.1,
                         help=tr("Keeps very small crops out of the top of the list."))
    group_pick = f2.selectbox(tr("Restrict to cluster"), [tr("All crops")] + list(profiles["group"]))
    ranking = V.water_efficiency_ranking(top=15, min_area_share_pct=min_area)
    if group_pick != tr("All crops"):
        keep = set(profiles.loc[profiles["group"] == group_pick, "cluster"])
        if keep:
            ranking = ranking[ranking["crop"].isin(table.loc[table["cluster"].isin(keep), "crop"])]
    _rank = ranking.copy()
    _rank["crop"] = _rank["crop"].map(lambda c: c if len(c) <= 28 else c[:27].rstrip() + ".")
    st.dataframe(_rank[["crop", "efficiency_rank", "water_productivity_kg_1000m3", "yield_kg_feddan",
                          "area_share_pct"]]
                 .rename(columns={"crop": "crop", "efficiency_rank": "rank",
                                  "water_productivity_kg_1000m3": "kg/1000 m3",
                                  "yield_kg_feddan": "yield (kg/feddan)", "area_share_pct": "area %"}).round(2),
                 hide_index=True, width="stretch",
                 column_config={"crop": st.column_config.TextColumn(width="medium"),
                                "rank": st.column_config.NumberColumn(width="small"),
                                "kg/1000 m3": st.column_config.NumberColumn(width="small"),
                                "yield (kg/feddan)": st.column_config.NumberColumn(width="small"),
                                "area %": st.column_config.NumberColumn(width="small")})
    st.caption(tr("Ranking = output per 1000 m3 of area-allocated water. Because allocation is proportional to area, this is "
                  "the same ordering as yield. It answers 'which crops give the most output per feddan', not 'which crops "
                  "use the least water'."))

# ------------------------------------------------------------------ tab 2: 2030 gap
with tab2:
    series = projection["series"]
    st.markdown("#### " + tr("The physical water gap, and where a simple model puts it in 2030"))
    st.caption(tr("Gap = total water withdrawal minus total renewable freshwater resources (bcm). Positive means demand "
                  "exceeds the renewable resource."))

    fig = go.Figure()
    last_year, last_gap = projection["last_year"], projection["last_gap_bcm"]
    target = projection["target_year"]
    xs = [last_year, target]
    for label, lo, hi, colour, opacity in (("95% interval", primary["low95"], primary["high95"], LIGHT_BLUE, 0.18),
                                           ("80% interval", primary["low80"], primary["high80"], BLUE, 0.22)):
        fig.add_trace(go.Scatter(x=xs + xs[::-1], y=[lo, lo, hi, hi], fill="toself", fillcolor=colour,
                                 opacity=opacity, line=dict(width=0), name=label, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=series["year"], y=series["gap_bcm"], mode="lines+markers", name=tr("historical gap"),
                             line=dict(color=NAVY, width=3), marker=dict(size=5)))
    official = series[series["official"]]
    fig.add_trace(go.Scatter(x=official["year"], y=official["gap_bcm"], mode="markers", name=tr("official withdrawal years"),
                             marker=dict(size=11, color=GOLD, symbol="circle-open", line=dict(width=2))))
    fig.add_trace(go.Scatter(x=[last_year, target], y=[last_gap, primary["forecast"]], mode="lines+markers",
                             name=tr("trend projection"), line=dict(color=GOLD, width=3, dash="dash"),
                             marker=dict(size=9, symbol="diamond")))
    fig.add_annotation(x=target, y=primary["forecast"], text=f"{primary['forecast']:.1f} bcm",
                       showarrow=True, arrowhead=2, ay=-30, font=dict(color=NAVY, size=13))
    fig.update_xaxes(title=tr("Year"))
    fig.update_yaxes(title=tr("Water gap (bcm)"))
    st.plotly_chart(style_fig(fig, tr("Water gap: history, official years and the 2030 projection"), height=440),
                    width="stretch")

    c = st.columns(3)
    kpi(c[0], tr(f"Gap {target} (bcm)"), f"{primary['forecast']:.1f}",
        f"95% interval {primary['low95']:.1f} - {primary['high95']:.1f}")
    kpi(c[1], tr(f"Withdrawal {target} (bcm)"), f"{projection['projected_withdrawal_bcm']:.1f}",
        f"renewable {projection['renewable_bcm']:.1f} bcm (constant in the data)")
    kpi(c[2], tr("Trend"), f"{primary['slope_per_year']:+.2f} bcm/yr", f"fit on {primary['fit_on']}")

    st.markdown("#### " + tr("Models compared"))
    shown = projection["models"].copy()
    shown["model"] = shown["model"] + " - " + shown["fit_on"].str.replace(r"\s*\(.*\)", "", regex=True)
    st.dataframe(shown[["model", "forecast", "low80", "high80", "low95", "high95"]]
                 .rename(columns={"model": "model (and what it was fitted on)", "forecast": f"{target} (bcm)",
                                  "low80": "80% low", "high80": "80% high", "low95": "95% low", "high95": "95% high"})
                 .round(2), hide_index=True, width="stretch")
    st.markdown("#### " + tr("Backtest against persistence"))
    st.dataframe(projection["backtest"].rename(columns={"model": "model", "one_step_MAE_bcm": "1-step MAE (bcm)",
                                                        "7yr_holdout_MAE_bcm": "7-year holdout MAE (bcm)"}).round(2),
                 hide_index=True, width="stretch")
    st.caption(tr("Persistence (last year's value) is the baseline every model has to beat. It wins on one-step-ahead, "
                  "where the series barely moves; the trend wins on the 7-year holdout, which is the horizon that matters "
                  "for 2030. With 24 points neither result is strong, which is why the interval is the headline."))
    for caveat in projection["caveats"]:
        warn(caveat)

# ------------------------------------------------------------------ tab 3: anomalies
with tab3:
    st.markdown("#### " + tr("Years whose year-over-year change is unusual"))
    st.caption(V.CAVEAT_ANOMALIES)
    z = anomalies["z"]
    labels = [anomalies["labels"].get(col, col) for col in z.columns]
    fig = go.Figure(go.Heatmap(z=z.to_numpy().T, x=z.index.to_numpy(), y=labels,
                               colorscale=[[0.0, "#2E8B57"], [0.5, "#F7FAFD"], [1.0, "#C0562F"]],
                               zmid=0, zmin=-5, zmax=5, colorbar=dict(title="robust z")))
    for year in flagged["year"]:
        fig.add_vrect(x0=int(year) - 0.5, x1=int(year) + 0.5, fillcolor=GOLD, opacity=0.16, line_width=0,
                      layer="below")
    fig.update_xaxes(title=tr("Year (change from the year before)"))
    st.plotly_chart(style_fig(fig, tr("How far each indicator moved, by year (gold = flagged)"), height=430),
                    width="stretch")

    st.markdown("#### " + tr("Flagged years and why"))
    for _, row in flagged.iterrows():
        with st.container():
            st.markdown(f"**{int(row['year'])}** - {tr('anomaly score')} {row['anomaly_score']:.2f}, "
                        f"{int(row['n_extreme'])} {tr('indicators beyond the robust threshold')}")
            st.write(row["explanation"])
            if row["data_flag_note"]:
                warn(row["data_flag_note"])
    _table = anomalies["table"][anomalies["table"]["flagged"]][["year", "n_extreme", "explanation"]].copy()
    _table["explanation"] = _table["explanation"].map(
        lambda t: t if len(t) <= 72 else t[:70].rstrip() + "...")
    st.dataframe(_table.rename(columns={"year": "year", "n_extreme": "extreme indicators",
                                        "explanation": "what moved (first drivers)"}),
                 hide_index=True, width="stretch")
    _clean = int((~anomalies["table"]["flagged"]).sum())
    st.caption(tr("Table shows the flagged years only. The other {n} years are in the heatmap above: none of them had "
                  "more than two indicators beyond the threshold.").format(n=_clean))

st.divider()
st.caption(tr("All three analyses use the existing 2000-2023 data and do not retrain the declared models. The ML page "
              "remains the honest comparison: where a baseline won, it is still declared as the model."))
