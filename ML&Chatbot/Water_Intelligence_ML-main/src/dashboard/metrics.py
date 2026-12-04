"""KPI definitions for the Power BI dashboards (computed from data.build_annual(); never hard-coded).

Semantics reproduced from the Power BI report: with the slicer on "All" every KPI card shows the LATEST year (2023);
choosing a year shows that year. "Temperature rise" = mean of the 10 years ending in the selected year minus the
2000-2009 baseline (formula inferred: it reconciles to the displayed 0.69; see reports/dashboard_validation.md).
"""
from __future__ import annotations
from dataclasses import dataclass
import pandas as pd

LATEST = 2023


def resolve_year(year) -> int:
    return LATEST if year in (None, "All") else int(year)


@dataclass
class KPI:
    key: str
    label: str
    value: float
    text: str
    unit: str = ""


def _m(v, d=1):          # millions
    return f"{v/1e6:.{d}f}M"


def temp_rise(a: pd.DataFrame, y: int) -> float:
    base = a["temp_baseline"].iloc[0]
    return float(a["temp_c"].loc[max(2000, y - 9):y].mean() - base)


def crop_growth(a: pd.DataFrame, y: int) -> float:
    return float(a.loc[y, "crop_output_t"] / a.loc[2000, "crop_output_t"] - 1) * 100


def kpis(a: pd.DataFrame, dash: str, year=None) -> list[KPI]:
    y = resolve_year(year)
    r = a.loc[y]
    if dash == "overview":
        return [KPI("stress", "Water Availability", r.stress, f"{r.stress:.1f}", "% (SDG 6.4.2)"),
                KPI("crop", "Agricultural Output", r.crop_output_t, _m(r.crop_output_t), ""),
                KPI("elec", "Electricity Generated", r.elec_total, f"{r.elec_total:.1f}", "billion kWh"),
                KPI("temp", "Climate Index", r.temp_c, f"{r.temp_c:.1f}", "°C, annual mean"),
                KPI("gdp", "Economic Impact", r.gdp / 1e9, f"{r.gdp/1e9:.1f}bn", "current US$")]
    if dash == "water":
        return [KPI("stress", "Water Stress", r.stress, f"{r.stress:.1f}"),
                KPI("renew", "Renewable water bn m³", r.renew_bcm, f"{r.renew_bcm:.1f}"),
                KPI("wd", "Water withdrawal bn m³", r.total_wd, f"{r.total_wd:.1f}"),
                KPI("pc", "Renewable per capita", r.renew_pc, f"{r.renew_pc:.0f}"),
                KPI("dep", "Dependency ratio (%)", r.dependency, f"{r.dependency:.1f}")]
    if dash == "agriculture":
        g = crop_growth(a, y)
        return [KPI("crop", "Crop Output (tonnes)", r.crop_output_t, _m(r.crop_output_t)),
                KPI("growth", "Output Growth Since 2000", g, f"{g:.1f}%"),
                KPI("farm", "Farm Water (bn m³)", r.agri_wd, f"{r.agri_wd:.2f}"),
                KPI("prod", "Output per m³ (kg)", r.ag_productivity, f"{r.ag_productivity:.2f}"),
                KPI("dep", "Water From Abroad (%)", r.dependency, f"{r.dependency:.1f}")]
    if dash == "energy":
        return [KPI("elec", "Electricity (bn kWh)", r.elec_total, f"{r.elec_total:.2f}"),
                KPI("wd", "Water Withdrawn (bn m³)", r.total_wd, f"{r.total_wd:.2f}"),
                KPI("pc", "Water per Person (m³)", r.renew_pc, f"{r.renew_pc:.0f}"),
                KPI("hydro", "Hydro Share (%)", r.hydro_share, f"{r.hydro_share:.1f}%"),
                KPI("cap", "Capacity (million kW)", r.capacity, f"{r.capacity:.1f}")]
    if dash == "climate":
        tr = temp_rise(a, y)
        return [KPI("temp", "Avg. Temperature", r.temp_c, f"{r.temp_c:.2f}"),
                KPI("rise", "Temperature Rise", tr, f"{tr:.2f}"),
                KPI("stress", "Water Stress", r.stress, f"{r.stress:.2f}"),
                KPI("dep", "Water Dependency", r.dependency, f"{r.dependency:.1f}"),
                KPI("pc", "Water per Capita", r.renew_pc, f"{r.renew_pc:.0f}")]
    if dash == "economy":
        return [KPI("gdp", "GDP (current US$)", r.gdp / 1e9, f"{r.gdp/1e9:.2f}bn"),
                KPI("growth", "GDP Growth (annual %)", r.gdp_growth, f"{r.gdp_growth:.1f}%"),
                KPI("wd", "Water Withdrawal (billion m³)", r.total_wd, f"{r.total_wd:.2f}"),
                KPI("stress", "Water Stress – SDG 6.4.2 (%)", r.stress, f"{r.stress:.2f}"),
                KPI("eff", "GDP per m³ of Water", r.gdp_per_m3, f"${r.gdp_per_m3:.2f}")]
    if dash == "trade":
        return [KPI("imp", "Imports (% of GDP)", r.imports_pct, f"{r.imports_pct:.1f}%"),
                KPI("exp", "Exports (% of GDP)", r.exports_pct, f"{r.exports_pct:.1f}%"),
                KPI("net", "Net Trade Balance", r.net_trade_pct, f"{r.net_trade_pct:.1f}%"),
                KPI("wimp", "Wheat Imports (million tonnes)", r.wheat_imports_t / 1e6, f"{r.wheat_imports_t/1e6:.2f}"),
                KPI("wdep", "Wheat Import Dependency (%)", r.wheat_dependency, f"{r.wheat_dependency:.1f}%")]
    raise KeyError(dash)


def sector_shares(a: pd.DataFrame, year=None) -> pd.Series:
    r = a.loc[resolve_year(year)]
    s = pd.Series({"Agricultural": r.agri_wd, "Industrial": r.ind_wd, "Municipal": r.mun_wd})
    return s / s.sum() * 100
