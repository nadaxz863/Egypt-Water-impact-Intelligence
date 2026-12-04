"""Historical analytics: indicator lookup, trends, comparisons, correlations, sustainability index."""
from __future__ import annotations
import difflib
from functools import lru_cache
import numpy as np
import pandas as pd
from src.database.datastore import load_table

CLIMATE_DESC = {
    "t2m_celsius": ("2 m air temperature", "degC"), "t2m": ("2 m air temperature", "K"),
    "tp": ("Total precipitation (ERA5 annual aggregate)", "as in source file"),
    "swvl1": ("Volumetric soil water, layer 1", "m3/m3"), "slhf": ("Surface latent heat flux", "J/m2"),
    "ssrd": ("Surface solar radiation downwards", "J/m2"), "pev": ("Potential evaporation", "m"),
    "ro": ("Runoff", "m"), "sro": ("Surface runoff", "m"), "e": ("Evaporation", "m"),
    "u10": ("10 m U wind component", "m/s"), "v10": ("10 m V wind component", "m/s"),
}
WATER_SYMBOL = {"A": "official figure", "E": "estimated value", "I": "imputed (interpolated or carried forward)",
                "X": "external organisation"}
SOURCE_FILE = {"water": "Water_Clean.csv (FAO AQUASTAT)", "economic": "Economic_Clean.csv (World Bank)",
               "electricity_sources": "Electricity_sources_clean.csv (Ember)",
               "electricity_export": "Electricty_export.csv (EIA)", "climate": "Climate_Cleaned.csv (ERA5)",
               "agriculture": "Agriculture_Clean_General.csv (FAOSTAT)"}


@lru_cache(maxsize=1)
def indicator_table() -> pd.DataFrame:
    """Unified long table: dataset, indicator, year, value, unit, quality_note, source."""
    parts = []
    w = load_table("water_long")
    parts.append(pd.DataFrame({"dataset": "water", "indicator": w["indicator"], "year": w["year"], "value": w["value"],
                               "unit": w["unit"], "quality_note": w["symbol"].map(WATER_SYMBOL)}))
    e = load_table("economic_long")
    parts.append(pd.DataFrame({"dataset": "economic", "indicator": e["indicator"], "year": e["year"], "value": e["value"],
                               "unit": "as in indicator name", "quality_note": ""}))
    s = load_table("electricity_sources")
    for col in ["Bioenergy", "Coal", "Gas", "Hydro", "Other fossil", "Solar", "Wind", "total_twh", "renewable_twh"]:
        parts.append(pd.DataFrame({"dataset": "electricity_sources", "indicator": {"total_twh": "Total generation",
                                   "renewable_twh": "Renewable generation (Hydro+Solar+Wind+Bioenergy)"}.get(col, col) + " (generation)",
                                   "year": s["year"], "value": s[col], "unit": "TWh", "quality_note": ""}))
    parts.append(pd.DataFrame({"dataset": "electricity_sources", "indicator": "Renewable share of generation",
                               "year": s["year"], "value": s["renewable_share_pct"], "unit": "%",
                               "quality_note": "calculated: renewable / total x 100"}))
    x = load_table("electricity_export")
    gen = x["unit"] == "billion kWh"
    xv = x["value"].where(~gen, x["value"] / 1000)
    parts.append(pd.DataFrame({"dataset": "electricity_export", "indicator": x["indicator"].str.replace(r"\(billion kWh\)", "(generation)", regex=True),
                               "year": x["year"], "value": xv, "unit": x["unit"].where(~gen, "TWh"),
                               "quality_note": np.where(gen, "unit corrected: source label 'billion kWh' is 1000x too large (really million kWh)", "")}))
    c = load_table("climate")
    for col, (desc, unit) in CLIMATE_DESC.items():
        if col in c:
            parts.append(pd.DataFrame({"dataset": "climate", "indicator": f"{col} - {desc}", "year": c["year"],
                                       "value": c[col], "unit": unit, "quality_note": ""}))
    t = pd.concat(parts, ignore_index=True).dropna(subset=["value"])
    t["quality_note"] = t["quality_note"].fillna("")
    t["source"] = t["dataset"].map(SOURCE_FILE)
    return t


def find_indicators(query: str, dataset: str | None = None, limit: int = 8) -> pd.DataFrame:
    t = indicator_table()
    names = t[["dataset", "indicator"]].drop_duplicates()
    if dataset:
        names = names[names["dataset"] == dataset]
    q = query.lower().strip()
    toks = [w for w in q.replace(",", " ").split() if len(w) > 2]
    def score(n):
        nl = n.lower()
        hit = sum(tk in nl for tk in toks) / max(len(toks), 1)
        return hit * 2 + difflib.SequenceMatcher(None, q, nl).ratio()
    names = names.assign(score=names["indicator"].map(score)).sort_values("score", ascending=False)
    return names.head(limit)[["dataset", "indicator"]].reset_index(drop=True)


def get_series(indicator: str, dataset: str | None = None) -> pd.DataFrame:
    t = indicator_table()
    m = t[t["indicator"] == indicator]
    if dataset:
        m = m[m["dataset"] == dataset]
    return m.sort_values("year").reset_index(drop=True)


def trend(s: pd.DataFrame) -> dict:
    s = s.dropna(subset=["value"])
    if len(s) < 3:
        return {"slope_per_year": None, "note": "fewer than 3 points"}
    k = np.polyfit(s["year"], s["value"], 1)
    return {"slope_per_year": float(k[0]), "first": [int(s.year.iloc[0]), float(s.value.iloc[0])],
            "last": [int(s.year.iloc[-1]), float(s.value.iloc[-1])],
            "pct_change_first_to_last": float((s.value.iloc[-1] / s.value.iloc[0] - 1) * 100) if s.value.iloc[0] else None,
            "distinct_values": int(s["value"].nunique())}


def correlation(master_cols: list[str]) -> dict:
    """Pearson on LEVELS (inflated by shared trends) and on first DIFFERENCES (trend removed)."""
    m = load_table("annual_master")[["year"] + master_cols].dropna()
    return {"levels": m[master_cols].corr(), "first_differences": m[master_cols].diff().dropna().corr(),
            "n_years": int(len(m)),
            "note": "Correlation is not causation. Level correlations are inflated when both series trend over time; "
                    "first-difference correlations remove most of that. Imputed water values add further artificial structure."}


def crop_list() -> list[str]:
    return sorted(load_table("agriculture")["crop"].unique())


def crop_series(crop: str) -> pd.DataFrame:
    a = load_table("agriculture")
    return a[a["crop"] == crop].sort_values("year")


def match_crop(name: str) -> list[str]:
    crops = crop_list()
    exact = [c for c in crops if c.lower() == name.lower()]
    if exact:
        return exact
    sub = [c for c in crops if name.lower() in c.lower()]
    return sub or difflib.get_close_matches(name, crops, n=5, cutoff=0.5)


SUSTAINABILITY_COMPONENTS = [
    # column in annual_master, label, direction (+1 higher is better, -1 lower is better)
    ("water_stress_pct", "Water stress (lower is better)", -1),
    ("trwr_per_capita_m3", "Renewable water per capita (higher is better)", +1),
    ("renewable_share_pct", "Renewable share of electricity (higher is better)", +1),
    ("food_production_index", "Food production index (higher is better)", +1),
    ("gdp_per_capita_usd", "GDP per capita (higher is better)", +1),
]


def sustainability_index() -> pd.DataFrame:
    """Transparent decision-support index (NOT a trained model).
    Each component is min-max normalised over 2000-2023 to 0-100 (direction-adjusted), then averaged with
    EQUAL weights over the components available that year (missing values are skipped, not imputed)."""
    m = load_table("annual_master")
    out = pd.DataFrame({"year": m["year"]})
    for col, label, d in SUSTAINABILITY_COMPONENTS:
        v = m[col]
        n = (v - v.min()) / (v.max() - v.min()) * 100
        out[col] = n if d > 0 else 100 - n
    comps = [c for c, _, _ in SUSTAINABILITY_COMPONENTS]
    out["n_components"] = out[comps].notna().sum(axis=1)
    out["sustainability_index"] = out[comps].mean(axis=1, skipna=True)
    return out
