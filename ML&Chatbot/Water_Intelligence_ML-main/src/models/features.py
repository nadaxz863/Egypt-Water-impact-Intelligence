"""Training-table builders. All features use information from years < t only (no leakage)."""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.config import PROCESSED
from src.models.common import add_lagged_context, lag_cols, load_master

MIN_CROP_YEARS = 20


def _crop_features(g: pd.DataFrame) -> pd.DataFrame:
    """g: one crop, columns year, area_feddan, yield_kg_per_feddan, production_ton.
    Adds a virtual next-year row (targets NaN) so prediction uses identical code."""
    g = g.set_index("year").sort_index()
    g = g.reindex(range(int(g.index.min()), int(g.index.max()) + 2))
    g["crop"] = g["crop"].ffill()
    out = pd.DataFrame(index=g.index)
    for name, col in [("y", "yield_kg_per_feddan"), ("p", "production_ton"), ("a", "area_feddan")]:
        out[f"{name}_lag1"] = g[col].shift(1)
        out[f"{name}_lag2"] = g[col].shift(2)
        out[f"{name}_roll3"] = g[col].shift(1).rolling(3).mean()
    out["yield_mom1"] = np.log(out["y_lag1"] / out["y_lag2"])
    out["yield_dev3"] = np.log(out["y_lag1"] / out["y_roll3"])
    out["prod_mom1"] = np.log(out["p_lag1"] / out["p_lag2"])
    out["prod_dev3"] = np.log(out["p_lag1"] / out["p_roll3"])
    out["area_mom1"] = np.log(out["a_lag1"] / out["a_lag2"])
    out["log_y_lag1"] = np.log(out["y_lag1"])
    out["log_p_lag1"] = np.log(out["p_lag1"])
    out["log_a_lag1"] = np.log(out["a_lag1"])
    out["yield_kg_per_feddan"] = g["yield_kg_per_feddan"]
    out["production_ton"] = g["production_ton"]
    out["area_feddan"] = g["area_feddan"]
    out["crop"] = g["crop"]
    return out.reset_index().rename(columns={"index": "year"})


def build_crop_panel(include_future: bool = True) -> pd.DataFrame:
    ag = pd.read_csv(PROCESSED / "agriculture_crop_year.csv")
    counts = ag.groupby("crop")["year"].nunique()
    keep = counts[counts >= MIN_CROP_YEARS].index
    ag = ag[ag["crop"].isin(keep)]
    panel = pd.concat([_crop_features(g) for _, g in ag.groupby("crop")], ignore_index=True)
    panel = add_lagged_context(panel, load_master())
    last = int(ag["year"].max())
    if not include_future:
        panel = panel[panel["year"] <= last]
    need = ["y_lag1", "y_lag2", "y_roll3", "p_lag1", "p_lag2", "p_roll3", "a_lag1", "a_lag2"]
    panel = panel.dropna(subset=need + lag_cols()).reset_index(drop=True)
    return panel


YIELD_A = ["yield_mom1", "yield_dev3", "prod_mom1", "area_mom1", "log_y_lag1"]
PROD_A = ["prod_mom1", "prod_dev3", "yield_mom1", "area_mom1", "log_p_lag1"]


def feature_sets(task: str):
    base = YIELD_A if task == "yield" else PROD_A
    return {"A_history": base, "B_history_plus_context": base + lag_cols()}


# ------------------------------------------------------------- electricity (national, 1 row/year)
def build_electricity_table() -> pd.DataFrame:
    m = load_master()[["year", "total_twh", "Hydro"]].copy()
    m = m.set_index("year").reindex(range(int(m.year.min()), int(m.year.max()) + 2)).reset_index()
    m = m.rename(columns={"index": "year", "Hydro": "hydro_twh"})
    for c in ["total_twh", "hydro_twh"]:
        m[f"{c}_lag1"] = m[c].shift(1)
        m[f"{c}_lag2"] = m[c].shift(2)
        m[f"{c}_mom1"] = np.log(m[f"{c}_lag1"] / m[f"{c}_lag2"])
    m = add_lagged_context(m, load_master())
    return m.dropna(subset=["total_twh_lag2"] + lag_cols()).reset_index(drop=True)
