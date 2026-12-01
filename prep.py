"""Data audit + cleaning. Raw files are never modified; cleaned copies go to data/processed/.

Run:  python -m src.data.prep
"""
from __future__ import annotations
import json
import pandas as pd
import numpy as np
from src.config import RAW, PROCESSED, RAW_FILES, REPORTS


def read_raw(name: str) -> pd.DataFrame:
    return pd.read_csv(RAW / RAW_FILES[name], encoding="utf-8-sig")


# ----------------------------------------------------------------- cleaning
def clean_year(s: pd.Series) -> pd.Series:
    """Year as int; invalid years (outside 1900-2100) become NaN and rows get dropped by callers."""
    y = pd.to_numeric(s, errors="coerce")
    y = y.where((y >= 1900) & (y <= 2100))
    return y.astype("Int64")


def clean_agriculture(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    info = {"rows_raw": len(raw), "exact_duplicates_removed": int(raw.duplicated().sum())}
    df = raw.drop_duplicates().copy()
    df["Year"] = clean_year(df["Year"])
    df = df.dropna(subset=["Year", "Value"])
    # Import quantity (TCL domain) is trade, not crop production: excluded from crop tables
    info["non_crop_rows_excluded_TCL"] = int((df["Domain Code"] != "QCL").sum())
    df = df[df["Domain Code"] == "QCL"]
    info["negative_or_zero_values"] = int((df["Value"] <= 0).sum())
    df = df[df["Value"] > 0]
    dup_keys = int(df.duplicated(["Item Code (CPC)", "Element", "Year"]).sum())
    info["remaining_key_duplicates"] = dup_keys
    wide = df.pivot_table(index=["Item Code (CPC)", "Item", "Year"], columns="Element",
                          values="Value", aggfunc="first").reset_index()
    wide.columns.name = None
    wide = wide.rename(columns={"Item Code (CPC)": "item_code", "Item": "crop", "Year": "year",
                                "Area harvested": "area_feddan", "Yield": "yield_kg_per_feddan",
                                "Production": "production_ton"})
    wide["year"] = wide["year"].astype(int)
    wide["item_code"] = wide["item_code"].astype(int)
    full = wide.dropna(subset=["area_feddan", "yield_kg_per_feddan", "production_ton"]).copy()
    info["crop_year_rows_incomplete_dropped"] = int(len(wide) - len(full))
    # identity check: production(t) = yield(kg/fed) * area(fed) / 1000
    ratio = full["yield_kg_per_feddan"] * full["area_feddan"] / 1000 / full["production_ton"]
    info["identity_yield_x_area_median_ratio"] = float(ratio.median())
    info["identity_within_2pct_share"] = float(((ratio - 1).abs() < 0.02).mean())
    info["crops_total"] = int(full["crop"].nunique())
    flags = df[df["Element"] == "Production"][["Item", "Year", "Flag"]].rename(
        columns={"Item": "crop", "Year": "year", "Flag": "production_flag"})
    flags["year"] = flags["year"].astype(int)
    full = full.merge(flags, on=["crop", "year"], how="left")
    return full.sort_values(["crop", "year"]).reset_index(drop=True), info


def clean_water(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    info = {"rows_raw": len(raw), "exact_duplicates_removed": int(raw.duplicated().sum())}
    df = raw.drop_duplicates().copy()
    df["Year"] = clean_year(df["Year"])
    df = df.dropna(subset=["Year", "Value"])
    info["remaining_key_duplicates"] = int(df.duplicated(["Variable", "Year"]).sum())
    df = df.drop_duplicates(["Variable", "Year"], keep="first")
    long = df[["VariableGroup", "Subgroup", "Variable", "Year", "Value", "Unit", "Symbol"]].copy()
    long.columns = ["group", "subgroup", "indicator", "year", "value", "unit", "symbol"]
    long["year"] = long["year"].astype(int)
    wide = long.pivot_table(index="year", columns="indicator", values="value", aggfunc="first")
    wide.columns.name = None
    return long.sort_values(["indicator", "year"]).reset_index(drop=True), wide.reset_index(), info


def clean_climate(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.drop_duplicates().copy()
    df["Year"] = clean_year(df["Year"])
    df = df.dropna(subset=["Year"]).astype({"Year": int}).rename(columns={"Year": "year"})
    df["t2m_celsius"] = df["t2m"] - 273.15   # ERA5 t2m is in Kelvin
    return df.sort_values("year").reset_index(drop=True)


RENEWABLE_SERIES = ["Hydro", "Solar", "Wind", "Bioenergy"]
SOURCE_SERIES = ["Bioenergy", "Coal", "Gas", "Hydro", "Other fossil", "Solar", "Wind"]


def clean_electricity_sources(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    info = {"rows_raw": len(raw), "exact_duplicates_removed": int(raw.duplicated().sum())}
    df = raw.drop_duplicates().copy()
    df["year"] = clean_year(df["date"])
    df = df.dropna(subset=["year"])
    wide = df.pivot_table(index="year", columns="series", values="generation_twh", aggfunc="first")
    wide.columns.name = None
    wide = wide.reset_index()
    wide["year"] = wide["year"].astype(int)
    wide = wide.rename(columns={"Total generation": "total_twh"})
    wide["sum_of_sources_twh"] = wide[SOURCE_SERIES].sum(axis=1)
    gap = (wide["sum_of_sources_twh"] - wide["total_twh"]).abs()
    info["max_abs_gap_sum_sources_vs_total_twh"] = float(gap.max())
    info["sources_mutually_exclusive_sum_matches_total_within_0.1TWh"] = bool((gap < 0.1).all())
    wide["renewable_twh"] = wide[RENEWABLE_SERIES].sum(axis=1)
    wide["renewable_share_pct"] = wide["renewable_twh"] / wide["total_twh"] * 100
    wide["hydro_share_pct"] = wide["Hydro"] / wide["total_twh"] * 100
    return wide, info


def clean_electricity_export(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    info = {"rows_raw": len(raw), "exact_duplicates_removed": int(raw.duplicated().sum())}
    df = raw.drop_duplicates().copy()
    df["Year"] = clean_year(df["Year"])
    df = df.dropna(subset=["Year", "Value"])
    df["Level_Indicator"] = df["Level_Indicator"].astype(str)
    df["Year"] = df["Year"].astype(int)
    info["negative_values"] = int((df["Value"] < 0).sum())
    long = df.rename(columns={"API": "api", "Indicator": "indicator", "Year": "year",
                              "Value": "value", "Level_Indicator": "level"})
    long["unit"] = long["indicator"].str.extract(r"\(([^)]+)\)$")[0]
    # generation (billion kWh) rows only, wide, for modelling cross-checks
    gen = long[long["unit"] == "billion kWh"].copy()
    gen["name"] = gen["indicator"].str.replace(r"\s*\(billion kWh\)", "", regex=True)
    gen.loc[gen["level"] == "2", "name"] = "Total generation"
    # UNIT FIX: values labelled "billion kWh" are ~1000x too large vs Ember TWh (e.g. 2000 total 78,241.8
    # vs 73.3 TWh), i.e. they are really million kWh (= GWh). We divide by 1000 to get TWh and verify
    # against the Ember series in run().
    gen["value"] = gen["value"] / 1000.0
    info["generation_unit_fix"] = "EIA 'billion kWh' rows divided by 1000 (really million kWh = GWh) -> TWh"
    gw = gen.pivot_table(index="year", columns="name", values="value", aggfunc="first").reset_index()
    gw.columns.name = None
    return long.reset_index(drop=True), gw, info


def clean_economic(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    info = {"rows_raw": len(raw), "exact_duplicates_removed": int(raw.duplicated().sum())}
    df = raw.drop_duplicates().copy()
    df["Year"] = clean_year(df["Year"])
    df = df.dropna(subset=["Year", "Value"]).astype({"Year": int})
    long = df.rename(columns={"Indicator Name": "indicator", "Indicator Code": "code",
                              "Year": "year", "Value": "value", "Category": "category"})[
        ["category", "indicator", "code", "year", "value"]]
    wide = long.pivot_table(index="year", columns="code", values="value", aggfunc="first").reset_index()
    wide.columns.name = None
    notes = []
    neg = long[(long["value"] < 0) & (~long["code"].isin(["EG.IMP.CONS.ZS", "NE.GDI.TOTL.ZS"]))]
    for code, g in neg.groupby("code"):
        notes.append(f"{g['indicator'].iloc[0]}: {len(g)} negative values (kept, flagged as suspect)")
    info["suspect_values"] = notes
    # Known unit problems seen in the audit
    info["unit_warnings"] = [
        "'Annual freshwater withdrawals, total (% of internal resources)' is 5,703-7,750 % because "
        "Egypt's internal renewable resources are only ~1 BCM; it is not used for modelling.",
        "'Renewable internal freshwater resources, total' is constant 1.0 BCM; not used for modelling.",
    ]
    return long, wide, info


# ----------------------------------------------------------------- catalog
def build_catalog(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per indicator: coverage, unit, number of distinct values, static flag."""
    rows = []
    for ds, (df, name_col, unit_col) in tables.items():
        for ind, g in df.groupby(name_col):
            unit = g[unit_col].iloc[0] if unit_col in g else ""
            vals = g["value"]
            rows.append(dict(dataset=ds, indicator=ind, unit=unit, year_min=int(g["year"].min()),
                             year_max=int(g["year"].max()), n_obs=int(g["year"].nunique()),
                             n_unique_values=int(vals.nunique()),
                             static_value=bool(vals.nunique() == 1 and g["year"].nunique() > 1),
                             min=float(vals.min()), max=float(vals.max())))
    return pd.DataFrame(rows)


def build_annual_master(water_w, water_long, climate, elec, econ_w) -> pd.DataFrame:
    """One row per year (Year is the common key; every source is already 1 row/year here)."""
    keep_w = {
        "Agricultural water withdrawal": "agri_withdrawal_bcm",
        "Total water withdrawal": "total_withdrawal_bcm",
        "Municipal water withdrawal": "municipal_withdrawal_bcm",
        "Industrial water withdrawal": "industrial_withdrawal_bcm",
        "SDG 6.4.2. Water Stress": "water_stress_pct",
        "Total renewable water resources per capita": "trwr_per_capita_m3",
        "Total renewable water resources": "trwr_bcm",
        "Irrigated cropping intensity": "cropping_intensity_pct",
        "Total harvested irrigated crop area (full control irrigation)": "irrigated_harvested_area_feddan",
        "Irrigation water requirement": "irrigation_requirement_bcm",
    }
    w = water_w[["year"] + [c for c in keep_w if c in water_w]].rename(columns=keep_w)
    sym = water_long[water_long["indicator"] == "Agricultural water withdrawal"][["year", "symbol"]]
    # FAO symbols: A = official figure, E = estimated, I = imputed (interpolated / carried forward)
    sym = sym.assign(water_withdrawal_official=(sym["symbol"] == "A")).drop(columns="symbol")
    w = w.merge(sym, on="year", how="left")
    m = w.merge(climate, on="year", how="outer").merge(elec, on="year", how="outer")
    ec = econ_w.rename(columns={
        "NY.GDP.MKTP.CD": "gdp_usd", "NY.GDP.PCAP.CD": "gdp_per_capita_usd",
        "NY.GDP.MKTP.KD.ZG": "gdp_growth_pct", "FP.CPI.TOTL.ZG": "inflation_pct",
        "SP.POP.TOTL": "population", "EG.USE.ELEC.KH.PC": "elec_consumption_kwh_pc",
        "AG.PRD.FOOD.XD": "food_production_index"})
    keep = [c for c in ["year", "gdp_usd", "gdp_per_capita_usd", "gdp_growth_pct", "inflation_pct",
                        "population", "elec_consumption_kwh_pc", "food_production_index"] if c in ec]
    m = m.merge(ec[keep], on="year", how="outer").sort_values("year").reset_index(drop=True)
    return m


def run() -> dict:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    audit: dict = {}
    agri, audit["agriculture"] = clean_agriculture(read_raw("agriculture"))
    w_long, w_wide, audit["water"] = clean_water(read_raw("water"))
    climate = clean_climate(read_raw("climate"))
    elec, audit["electricity_sources"] = clean_electricity_sources(read_raw("electricity_sources"))
    ex_long, ex_gen, audit["electricity_export"] = clean_electricity_export(read_raw("electricity_export"))
    e_long, e_wide, audit["economic"] = clean_economic(read_raw("economic"))

    # EIA vs Ember cross-check (different sources, informational)
    if "Total generation" in ex_gen:
        j = elec.merge(ex_gen[["year", "Total generation"]], on="year")
        audit["electricity_export"]["eia_vs_ember_total_median_ratio"] = float(
            (j["Total generation"] / j["total_twh"]).median())

    master = build_annual_master(w_wide, w_long, climate, elec[["year", "total_twh", "Hydro", "renewable_twh",
                                                         "renewable_share_pct", "hydro_share_pct"]], e_wide)
    # missing-value policy: no imputation in tables; models drop incomplete rows; document counts
    audit["water"]["official_withdrawal_years"] = [int(y) for y in master.loc[master["water_withdrawal_official"] == True, "year"]]
    audit["water"]["note"] = ("Agricultural/total withdrawal are FAO 'imputed' (interpolated or carried forward) in "
                              "2001-2009 and 2018-2023; only 2000 and 2010-2017 are official. Water stress and "
                              "withdrawals are constant for 2017-2023.")
    audit["master_missing_per_column"] = {k: int(v) for k, v in master.isna().sum().items() if v}

    cat = build_catalog({
        "water": (w_long, "indicator", "unit"),
        "economic": (e_long.assign(unit=""), "indicator", "unit"),
        "electricity_export": (ex_long, "indicator", "unit"),
    })
    # agriculture catalog rows (per element, aggregated across crops)
    ag_rows = []
    for col, unit in [("area_feddan", "feddan"), ("yield_kg_per_feddan", "kg/feddan"), ("production_ton", "Ton")]:
        ag_rows.append(dict(dataset="agriculture", indicator=col, unit=unit, year_min=int(agri.year.min()),
                            year_max=int(agri.year.max()), n_obs=int(agri.year.nunique()),
                            n_unique_values=int(agri[col].nunique()), static_value=False,
                            min=float(agri[col].min()), max=float(agri[col].max())))
    el_rows = [dict(dataset="electricity_sources", indicator=c, unit="TWh", year_min=int(elec.year.min()),
                    year_max=int(elec.year.max()), n_obs=int(elec[c].notna().sum()),
                    n_unique_values=int(elec[c].nunique()), static_value=False,
                    min=float(elec[c].min()), max=float(elec[c].max()))
               for c in SOURCE_SERIES + ["total_twh", "renewable_twh"]]
    cl_rows = [dict(dataset="climate", indicator=c, unit="ERA5 annual mean (see README)", year_min=int(climate.year.min()),
                    year_max=int(climate.year.max()), n_obs=int(climate[c].notna().sum()),
                    n_unique_values=int(climate[c].nunique()), static_value=False,
                    min=float(climate[c].min()), max=float(climate[c].max()))
               for c in climate.columns if c != "year"]
    cat = pd.concat([cat, pd.DataFrame(ag_rows + el_rows + cl_rows)], ignore_index=True)

    agri.to_csv(PROCESSED / "agriculture_crop_year.csv", index=False)
    w_long.to_csv(PROCESSED / "water_long.csv", index=False)
    w_wide.to_csv(PROCESSED / "water_wide.csv", index=False)
    climate.to_csv(PROCESSED / "climate.csv", index=False)
    elec.to_csv(PROCESSED / "electricity_sources_wide.csv", index=False)
    ex_long.to_csv(PROCESSED / "electricity_export_long.csv", index=False)
    ex_gen.to_csv(PROCESSED / "electricity_export_generation_twh.csv", index=False)
    e_long.to_csv(PROCESSED / "economic_long.csv", index=False)
    e_wide.to_csv(PROCESSED / "economic_wide.csv", index=False)
    master.to_csv(PROCESSED / "annual_master.csv", index=False)
    cat.to_csv(PROCESSED / "indicator_catalog.csv", index=False)
    (REPORTS / "data_audit.json").write_text(json.dumps(audit, indent=2, default=str))
    return audit


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, default=str))
