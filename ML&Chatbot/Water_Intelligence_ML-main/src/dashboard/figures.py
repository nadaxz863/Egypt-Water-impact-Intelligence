"""Plotly figure builders, one per Power BI visual. Each takes the annual frame `a` and the selected year `sel`
(int, or None for "All") and returns a plotly Figure. Titles live in the card header (views.py), not in the figure."""
from __future__ import annotations
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from . import theme as T
from .data import irrigated_crops, correlations, ECON_TREEMAP, TRADE_PIE
from .metrics import resolve_year


def rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2],16)},{int(h[2:4],16)},{int(h[4:6],16)},{alpha})"


def _dual() -> go.Figure:
    return make_subplots(specs=[[{"secondary_y": True}]])


def _style(fig: go.Figure, h: int = 300, xaxis: bool = True, legend: bool = True) -> go.Figure:
    fig.update_layout(
        height=h, margin=dict(l=8, r=8, t=8, b=8), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=T.FONT, size=11, color=T.NAVY_TEXT), bargap=0.28, hovermode="x unified",
        showlegend=legend, legend=dict(orientation="h", yanchor="top", y=-0.16, x=0, font=dict(size=10)),
        hoverlabel=dict(bgcolor="white", font=dict(color=T.NAVY_TEXT)))
    if xaxis:
        fig.update_xaxes(dtick=1, tickangle=-60, tickfont=dict(size=9), showgrid=False, linecolor=rgba(T.NAVY_DEEP, .35))
    fig.update_yaxes(gridcolor=rgba(T.TEAL, .15), zeroline=False, tickfont=dict(size=10))
    return fig


def _hl(fig: go.Figure, sel) -> go.Figure:
    """Highlight the selected year (the slicer / a clicked bar) with a gold band."""
    if sel is not None:
        fig.add_vrect(x0=sel - .5, x1=sel + .5, fillcolor=T.GOLD, opacity=.22, line_width=0, layer="below")
    return fig


def _bar(a, col, name, color, scale=1.0, **kw):
    return go.Bar(x=a.index, y=a[col] / scale, name=name, marker_color=color, **kw)


def _line(a, col, name, color, scale=1.0, spline=False, markers=True, fill=None, dash=None, **kw):
    return go.Scatter(x=a.index, y=a[col] / scale, name=name, mode="lines+markers" if markers else "lines",
                      line=dict(color=color, width=2.4, shape="spline" if spline else "linear", dash=dash),
                      marker=dict(size=6, color=color), fill=fill, fillcolor=rgba(color, .28) if fill else None, **kw)


# ------------------------------------------------------------------ Overview
def ov_withdrawal(a, sel):
    f = go.Figure()
    f.add_bar(x=a.index, y=a.agri_wd, name="Agricultural water withdrawal", marker_color=T.TEAL)
    f.add_bar(x=a.index, y=a.ind_wd, name="Industrial water withdrawal", marker_color=T.CYAN)
    f.add_bar(x=a.index, y=a.mun_wd, name="Municipal water withdrawal", marker_color=T.GOLD)
    f.update_layout(barmode="stack")
    return _hl(_style(f, 250), sel)


def ov_agri_vs_water(a, sel):
    f = _dual()
    f.add_trace(_line(a, "agri_wd", "Agricultural withdrawal (10^9 m3/yr)", T.TEAL, fill="tozeroy"), secondary_y=False)
    f.add_trace(_line(a, "crop_output_t", "Crop production (tonnes)", T.GOLD, 1e6, fill="tozeroy"), secondary_y=True)
    f.update_yaxes(ticksuffix="M", secondary_y=True, showgrid=False)
    return _hl(_style(f, 250), sel)


def ov_electricity(a, sel):
    f = go.Figure(go.Scatter(x=a.index, y=a.elec_total, name="Electricity generation (bn kWh)", mode="lines+markers+text",
                             line=dict(color=T.TEAL, width=2.4), marker=dict(size=5), fill="tozeroy",
                             fillcolor=rgba(T.TEAL, .28), text=a.elec_total.round().astype(int).astype(str),
                             textposition="top center", textfont=dict(size=8, color=T.NAVY_TEXT)))
    return _hl(_style(f, 250, legend=False), sel)


def ov_gdp_vs_water(a, sel):
    f = _dual()
    f.add_trace(_bar(a, "gdp", "GDP (US$ bn)", T.TEAL, 1e9), secondary_y=False)
    f.add_trace(_line(a, "total_wd", "Water withdrawal (10^9 m3/yr)", T.NAVY_DEEP), secondary_y=True)
    f.update_yaxes(showgrid=False, secondary_y=True)
    return _hl(_style(f, 250), sel)


# ------------------------------------------------------------------ Water
def wa_renewable_vs_withdrawal(a, sel):
    f = go.Figure()
    f.add_trace(_line(a, "total_wd", "Total Water Withdrawal Trend", T.NAVY_DEEP, markers=False, fill="tozeroy"))
    f.add_trace(_line(a, "renew_bcm", "Total Renewable Water Resources Trend", T.SKY_MID, markers=False))
    return _hl(_style(f, 260, xaxis=False), sel)


def wa_sector_donut(a, sel):
    r = a.loc[resolve_year(sel)]
    f = go.Figure(go.Pie(labels=["Agriculture", "Industrial", "Municipal"], values=[r.agri_wd, r.ind_wd, r.mun_wd], hole=.55,
                         marker=dict(colors=[T.TEAL, T.CYAN, T.GOLD]), sort=False, textinfo="percent",
                         texttemplate="%{percent:.2%}", textposition="outside", textfont=dict(color=T.GOLD_DARK, size=11)))
    return _style(f, 260, xaxis=False)


def wa_agri_vs_productivity(a, sel):
    f = _dual()
    f.add_trace(_bar(a, "agri_wd", "Agricultural withdrawal (10^9 m3/yr)", T.TEAL), secondary_y=False)
    f.add_trace(_line(a, "ag_productivity", "Agricultural Water Productivity", T.GOLD, markers=False, fill="tozeroy"), secondary_y=True)
    f.update_yaxes(showgrid=False, secondary_y=True)
    return _hl(_style(f, 260), sel)


def wa_elec_vs_stress(a, sel):
    f = _dual()
    f.add_trace(_bar(a, "elec_total", "Electricity (bn kWh)", T.TEAL), secondary_y=False)
    f.add_trace(_line(a, "stress", "Water stress (%)", T.GOLD, markers=False, dash="dot"), secondary_y=True)
    f.update_yaxes(showgrid=False, secondary_y=True)
    return _hl(_style(f, 260), sel)


def wa_temp_vs_stress(a, sel):
    f = _dual()
    f.add_trace(_bar(a, "warming", "Temperature Change vs 2000 (C)", T.TEAL), secondary_y=False)
    f.add_trace(_line(a, "stress", "Water stress (%)", T.GOLD, markers=False, spline=True, fill="tozeroy"), secondary_y=True)
    f.update_yaxes(showgrid=False, secondary_y=True)
    return _hl(_style(f, 260), sel)


def wa_efficiency(a, sel):
    f = _dual()
    f.add_trace(_bar(a, "total_wd", "Water withdrawal (10^9 m3/yr)", T.TEAL), secondary_y=False)
    f.add_trace(_line(a, "gdp_per_m3", "Water Use Efficiency (US$ GDP per m3)", T.GOLD, markers=False, spline=True, fill="tozeroy"), secondary_y=True)
    f.update_yaxes(showgrid=False, secondary_y=True)
    return _hl(_style(f, 260), sel)


# ------------------------------------------------------------------ Agriculture
def ag_output_vs_water(a, sel):
    f = go.Figure()
    f.add_trace(_line(a, "crop_output_idx", "Crop output", T.GREEN, markers=False, spline=True, fill="tozeroy"))
    f.add_trace(_line(a, "farm_water_idx", "Farm water use", T.TEAL, markers=False, spline=True))
    f.update_yaxes(title_text="Index (2000 = 100)")
    return _hl(_style(f, 260), sel)


def ag_water_used(a, sel):
    f = _dual()
    f.add_trace(_bar(a, "agri_wd", "Agricultural Water Withdrawal", T.TEAL), secondary_y=False)
    f.add_trace(_line(a, "ag_productivity", "Agricultural Water Productivity", T.GREEN, markers=False, spline=True), secondary_y=True)
    f.update_yaxes(showgrid=False, secondary_y=True)
    return _hl(_style(f, 260), sel)


def ag_wheat_supply(a, sel):
    f = _dual()
    f.add_trace(_bar(a, "wheat_prod_t", "Wheat Local Output", T.GREEN), secondary_y=False)
    f.add_trace(_bar(a, "wheat_imports_t", "Wheat Imports", T.GOLD), secondary_y=False)
    f.add_trace(_line(a, "agri_wd", "Agricultural Water Withdrawal", T.TEAL, markers=False, spline=True), secondary_y=True)
    f.update_layout(barmode="stack")
    f.update_yaxes(showgrid=False, secondary_y=True)
    return _hl(_style(f, 260), sel)


def ag_top_crops(a, sel):
    c = irrigated_crops()
    y = resolve_year(sel)
    d = c[(c.year == y) & (~c.crop.str.startswith("Other"))].nlargest(5, "area_feddan").sort_values("area_feddan")
    f = go.Figure(go.Bar(x=d.area_feddan, y=d.crop, orientation="h", marker_color=T.TEAL,
                         text=(d.area_feddan / 1e6).map("{:.1f}M".format), textposition="outside", cliponaxis=False))
    f.update_layout(hovermode="closest")
    _style(f, 260, xaxis=False, legend=False)
    f.update_xaxes(showgrid=True, gridcolor=rgba(T.TEAL, .15), tickformat=".1s")
    f.update_yaxes(showgrid=False)
    return f


# ------------------------------------------------------------------ Energy
def en_hydro_vs_generation(a, sel):
    f = go.Figure()
    f.add_trace(_line(a, "hydro_idx", "Hydro Index", T.TEAL, markers=False, spline=True))
    f.add_trace(_line(a, "elec_idx", "Generation Index", T.NAVY_DEEP, markers=False, spline=True))
    return _hl(_style(f, 260), sel)


def en_sources(a, sel):
    f = go.Figure()
    for col, nm, c in [("hydro", "Hydroelectricity", T.TEAL), ("gas", "Natural gas", T.GOLD), ("oil", "Oil", T.CYAN),
                       ("solar", "Solar", T.GREEN), ("wind", "Wind", "#7CC9A0")]:
        f.add_bar(x=a.index, y=a[col], name=nm, marker_color=c)
    f.update_layout(barmode="stack", barnorm="percent")
    f.update_yaxes(ticksuffix="%")
    return _hl(_style(f, 260), sel)


def en_who_uses(a, sel):
    f = go.Figure()
    f.add_bar(x=a.index, y=a.agri_wd, name="Agricultural", marker_color=T.GREEN)
    f.add_bar(x=a.index, y=a.ind_wd, name="Industrial", marker_color=T.NAVY_DEEP)
    f.add_bar(x=a.index, y=a.mun_wd, name="Municipal", marker_color=T.GOLD)
    f.update_layout(barmode="stack")
    return _hl(_style(f, 260), sel)


def en_power_vs_water(a, sel):
    f = _dual()
    f.add_trace(_bar(a, "elec_total", "Electricity Generated (billion kWh)", T.GOLD), secondary_y=False)
    f.add_trace(_line(a, "renew_pc", "Renewable Water per Capita", T.TEAL, markers=False, spline=True), secondary_y=True)
    f.update_yaxes(showgrid=False, secondary_y=True)
    return _hl(_style(f, 260), sel)


# ------------------------------------------------------------------ Climate
def cl_temp_vs_stress(a, sel):
    f = _dual()
    f.add_trace(_bar(a, "stress", "Water Stress (%)", T.TEAL), secondary_y=False)
    f.add_trace(_line(a, "temp_anom", "Temperature Anomaly (°C)", T.GOLD, markers=False, spline=True), secondary_y=True)
    f.update_yaxes(showgrid=False, secondary_y=True)
    return _hl(_style(f, 260), sel)


def cl_anomaly(a, sel):
    f = go.Figure(_line(a, "temp_anom", "Temperature anomaly (°C)", T.GOLD, spline=True))
    f.update_traces(marker=dict(size=7, color=T.CYAN, line=dict(color=T.GOLD, width=1.2)))
    return _hl(_style(f, 260, legend=False), sel)


def cl_heat_vs_farm(a, sel):
    f = _dual()
    f.add_trace(_bar(a, "agri_wd", "Water Withdrawal (bn m3/year)", T.TEAL), secondary_y=False)
    f.add_trace(_line(a, "temp_anom", "Temperature Anomaly (°C)", T.GOLD, markers=False, spline=True), secondary_y=True)
    f.update_yaxes(showgrid=False, secondary_y=True)
    return _hl(_style(f, 260), sel)


def cl_warming(a, sel):
    f = go.Figure(_line(a, "warming", "Warming since 2000 (°C)", T.TEAL, markers=False, spline=True))
    return _hl(_style(f, 260, legend=False), sel)


# ------------------------------------------------------------------ Economy
def ec_growth_vs_water(a, sel):
    f = _dual()
    f.add_trace(_bar(a, "total_wd", "Water Withdrawal (billion m3, left axis)", T.TEAL), secondary_y=False)
    f.add_trace(_line(a, "gdp", "GDP (current US$, right axis)", T.GOLD, 1e12, fill="tozeroy"), secondary_y=True)
    f.update_yaxes(showgrid=False, ticksuffix="T", secondary_y=True)
    return _hl(_style(f, 260), sel)


def ec_gdp_pc(a, sel):
    f = go.Figure(_bar(a, "gdp_pc", "GDP per capita (US$)", T.TEAL))
    return _hl(_style(f, 260, legend=False), sel)


def ec_treemap(a, sel):
    r = correlations(a, "total_wd", [k for k, _ in ECON_TREEMAP])
    r = r[r > 0].sort_values(ascending=False)
    pal = [T.TEAL, T.GREEN, T.CYAN, "#F28C28", "#43C6DD", T.SLATE, "#6F96A8", "#4A6572", T.SKY_MID]
    f = go.Figure(go.Treemap(labels=list(r.index), parents=[""] * len(r), values=list(r.values),
                             text=[f"{v:.2f}" for v in r.values], texttemplate="%{label}<br><b>%{text}</b>",
                             marker=dict(colors=pal[:len(r)]), textposition="bottom left", tiling=dict(pad=1)))
    f.update_layout(height=260, margin=dict(l=4, r=4, t=4, b=4), paper_bgcolor="rgba(0,0,0,0)",
                    font=dict(family=T.FONT, size=11, color="white"))
    return f


def ec_share_use_vs_gdp(a, sel):
    f = go.Figure()
    for col, nm, c in [("ag_wd_share", "Agriculture: share of water withdrawal", T.TEAL), ("ag_gdp_share", "Agriculture: share of GDP", T.CYAN),
                       ("ind_wd_share", "Industry: share of water withdrawal", T.GOLD), ("ind_gdp_share", "Industry: share of GDP", T.GREEN)]:
        f.add_bar(x=a.index, y=a[col], name=nm, marker_color=c)
    f.update_layout(barmode="stack", barnorm="percent")
    f.update_yaxes(ticksuffix="%")
    return _hl(_style(f, 260), sel)


# ------------------------------------------------------------------ Trade
def tr_exports_imports(a, sel):
    f = go.Figure()
    f.add_trace(_line(a, "exports_pct", "Exports (% of GDP)", T.TEAL, spline=True))
    f.add_trace(_line(a, "imports_pct", "Imports (% of GDP)", T.CYAN, spline=True))
    f.add_trace(_line(a, "net_trade_pct", "Net trade balance (% of GDP)", T.GOLD, spline=True))
    f.update_yaxes(ticksuffix="%")
    return _hl(_style(f, 260), sel)


def tr_wheat_vs_water(a, sel):
    f = _dual()
    f.add_trace(_bar(a, "wheat_imports_t", "Wheat imports (million t, left axis)", T.TEAL, 1e6), secondary_y=False)
    f.add_trace(_bar(a, "wheat_prod_t", "Wheat production (million t, left axis)", T.CYAN, 1e6), secondary_y=False)
    f.add_trace(_line(a, "agri_wd", "Agricultural water withdrawal (billion m3, right axis)", T.GOLD), secondary_y=True)
    f.update_layout(barmode="group")
    f.update_yaxes(showgrid=False, secondary_y=True)
    return _hl(_style(f, 260), sel)


def tr_wheat_vs_stress(a, sel):
    f = go.Figure()
    f.add_bar(x=a.index, y=a.wheat_imports_t / 1e6, name="Wheat imports (million tonnes)", marker_color=T.TEAL)
    f.add_bar(x=a.index, y=a.stress, name="Water stress – SDG 6.4.2 (%)", marker_color=T.CYAN)
    f.update_layout(barmode="stack")
    f.update_xaxes(autorange="reversed")
    return _hl(_style(f, 260), sel)


def tr_pie(a, sel):
    r = correlations(a, "agri_wd", TRADE_PIE)
    pos = r[r > 0]
    f = go.Figure(go.Pie(labels=list(pos.index), values=list(pos.values), sort=False, textinfo="percent",
                         texttemplate="%{percent:.2%}", marker=dict(colors=["#90B4CE", "#3A97B0", "#6BAEC4"]),
                         textfont=dict(color=T.NAVY_DEEP, size=12)))
    f.update_layout(height=260, margin=dict(l=4, r=4, t=4, b=4), paper_bgcolor="rgba(0,0,0,0)",
                    font=dict(family=T.FONT, size=11, color=T.NAVY_TEXT),
                    legend=dict(orientation="v", x=1.0, y=.5, font=dict(size=10)))
    return f
