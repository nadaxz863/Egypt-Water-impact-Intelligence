"""Data layer for the Power BI dashboards. Pure pandas (testable without Streamlit).

Source of truth = the project's SQL-derived tables:
  data/raw/*.csv           (the cleaned SQL query outputs; FAOSTAT / AQUASTAT exports contain DUPLICATED rows that must
                            be removed before any SUM - Power BI's reported numbers only reconcile after de-duplication)
  data/processed/*.csv     (project transformations: annual_master, EIA generation table)
Every column below documents its source. Nothing is hard-coded from the screenshots.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.config import RAW, PROCESSED, RAW_FILES

YEARS = list(range(2000, 2024))


def _dedupe(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    return df.drop_duplicates(subset=keys, keep="first")


def agriculture_frames() -> dict[str, pd.DataFrame]:
    a = pd.read_csv(RAW / RAW_FILES["agriculture"])
    a = _dedupe(a, ["Item Code (CPC)", "Element", "Year"])
    prod = a[a["Element"] == "Production"]
    wheat = a[a["Item"] == "Wheat"].pivot_table(index="Year", columns="Element", values="Value", aggfunc="sum")
    return {
        "crop_total": prod.groupby("Year")["Value"].sum().rename("crop_output_t"),
        "wheat_prod": wheat["Production"].rename("wheat_prod_t"),
        "wheat_imports": wheat["Import quantity"].rename("wheat_imports_t"),
    }


def irrigated_crops() -> pd.DataFrame:
    """Harvested irrigated temporary crop area by crop (feddan), de-duplicated. Columns: year, crop, area_feddan."""
    w = pd.read_csv(RAW / RAW_FILES["water"])
    w = _dedupe(w, ["Variable", "Year"])
    p = "Harvested irrigated temporary crop area: "
    w = w[w["Variable"].str.startswith(p)].copy()
    w["crop"] = w["Variable"].str.replace(p, "", regex=False)
    w = w[w["crop"] != "Total"]
    return w.rename(columns={"Year": "year", "Value": "area_feddan"})[["year", "crop", "area_feddan"]]


def water_dependency() -> pd.Series:
    w = pd.read_csv(RAW / RAW_FILES["water"])
    w = _dedupe(w, ["Variable", "Year"])
    return w[w["Variable"] == "Dependency ratio"].set_index("Year")["Value"].rename("dependency_pct")


def economic_wide() -> pd.DataFrame:
    e = pd.read_csv(RAW / RAW_FILES["economic"])
    e = _dedupe(e, ["Indicator Name", "Year"])
    return e.pivot_table(index="Year", columns="Indicator Name", values="Value")


def electricity_capacity() -> pd.Series:
    x = pd.read_csv(RAW / RAW_FILES["electricity_export"])
    x = _dedupe(x, ["Indicator", "Year"])
    return x[x["Indicator"] == "Capacity (million kW)"].set_index("Year")["Value"].rename("capacity_mkw")


def build_annual() -> pd.DataFrame:
    """One row per year (2000-2023) with every measure the six dashboards need."""
    m = pd.read_csv(PROCESSED / "annual_master.csv").set_index("year")
    eia = pd.read_csv(PROCESSED / "electricity_export_generation_twh.csv").set_index("year")
    ag = agriculture_frames()
    ec = economic_wide()
    d = pd.DataFrame(index=pd.Index(YEARS, name="year"))
    # --- water (annual_master <- Water_Clean) ---
    d["agri_wd"] = m["agri_withdrawal_bcm"]
    d["ind_wd"] = m["industrial_withdrawal_bcm"]
    d["mun_wd"] = m["municipal_withdrawal_bcm"]
    d["total_wd"] = m["total_withdrawal_bcm"]
    d["stress"] = m["water_stress_pct"]
    d["renew_bcm"] = m["trwr_bcm"]
    d["renew_pc"] = m["trwr_per_capita_m3"]
    d["dependency"] = water_dependency()
    # --- climate (annual_master <- Climate_Cleaned, ERA5 t2m in Kelvin -> Celsius) ---
    d["temp_c"] = m["t2m_celsius"]
    d["temp_baseline"] = d["temp_c"].loc[2000:2009].mean()          # anomaly baseline = 2000-2009 mean (reconciles to chart)
    d["temp_anom"] = d["temp_c"] - d["temp_baseline"]
    d["warming"] = d["temp_c"] - d["temp_c"].loc[2000]
    # --- agriculture (Agriculture_Clean_General, de-duplicated) ---
    d["crop_output_t"] = ag["crop_total"]
    d["wheat_prod_t"] = ag["wheat_prod"]
    d["wheat_imports_t"] = ag["wheat_imports"]
    d["crop_output_idx"] = d["crop_output_t"] / d["crop_output_t"].loc[2000] * 100
    d["farm_water_idx"] = d["agri_wd"] / d["agri_wd"].loc[2000] * 100
    d["ag_productivity"] = d["crop_output_t"] / d["agri_wd"] / 1e6        # kg of crop per m3 of agricultural withdrawal
    d["wheat_dependency"] = d["wheat_imports_t"] / (d["wheat_imports_t"] + d["wheat_prod_t"]) * 100
    # --- electricity (EIA generation table, billion kWh) ---
    d["elec_total"] = eia["Total generation"]
    d["hydro"] = eia["Hydroelectricity"]
    for c, n in [("Natural gas", "gas"), ("Oil", "oil"), ("Solar", "solar"), ("Wind", "wind")]:
        d[n] = eia[c]
    d["hydro_share"] = d["hydro"] / d["elec_total"] * 100
    d["hydro_idx"] = d["hydro"] / d["hydro"].loc[2000] * 100
    d["elec_idx"] = d["elec_total"] / d["elec_total"].loc[2000] * 100
    d["capacity"] = electricity_capacity()
    # --- economy (annual_master <- World Bank; Economic_Clean for ratios) ---
    d["gdp"] = m["gdp_usd"]
    d["gdp_pc"] = m["gdp_per_capita_usd"]
    d["gdp_growth"] = m["gdp_growth_pct"]
    d["gdp_per_m3"] = d["gdp"] / (d["total_wd"] * 1e9)
    d["imports_pct"] = ec["Imports of goods and services (% of GDP)"]
    d["exports_pct"] = ec["Exports of goods and services (% of GDP)"]
    d["net_trade_pct"] = d["exports_pct"] - d["imports_pct"]
    for k, col in [("ag_wd_share", "Annual freshwater withdrawals, agriculture (% of total freshwater withdrawal)"),
                   ("ind_wd_share", "Annual freshwater withdrawals, industry (% of total freshwater withdrawal)"),
                   ("ag_gdp_share", "Agriculture, forestry, and fishing, value added (% of GDP)"),
                   ("ind_gdp_share", "Industry (including construction), value added (% of GDP)")]:
        d[k] = ec[col]
    return d


# ---- correlation panels (Pearson r over all years, as in the Power BI "move with" visuals) ----
ECON_TREEMAP = [
    ("Food production index (2014-2016 = 100)", "Food production index (2014-2016 = 100)"),
    ("Population, total", "Population, total"),
    ("Electric power consumption (kWh per capita)", "Electric power consumption (kWh per capita)"),
    ("GDP (current US$)", "GDP (current US$)"),
    ("GDP per capita (current US$)", "GDP per capita (current US$)"),
    ("Inflation, consumer prices (annual %)", "Inflation, consumer prices (annual %)"),
    ("Services, value added (% of GDP)", "Services, value added (% of GDP)"),
    ("GDP growth (annual %)", "GDP growth (annual %)"),
    ("Industry (including construction), value added (% of GDP)", "Industry (including construction), value added (% of GDP)"),
]
TRADE_PIE = [
    "Merchandise trade (% of GDP)", "Imports of goods and services (% of GDP)", "Exports of goods and services (% of GDP)",
    "Agricultural raw materials imports (% of merchandise imports)", "Energy imports, net (% of energy use)",
    "Agricultural raw materials exports (% of merchandise exports)", "Food imports (% of merchandise imports)",
]


def correlations(annual: pd.DataFrame, target: str, items: list[str], years: list[int] | None = None) -> pd.Series:
    ec = economic_wide()
    ix = [y for y in (years or YEARS) if y in ec.index]
    s = {i: ec.loc[ix, i].corr(annual.loc[ix, target]) for i in items if i in ec.columns}
    return pd.Series(s)
