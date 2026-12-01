"""Load saved artifacts and make predictions through ONE code path (same feature code as training)."""
from __future__ import annotations
import json
from functools import lru_cache
import joblib
import numpy as np
import pandas as pd
from src.config import MODELS
from src.models.common import CONTEXT_COLS, lag_cols
from src.models.features import build_crop_panel, build_electricity_table

ROLES = ("selected", "sensitivity", "challenger")


class ModelUnavailable(RuntimeError):
    pass


@lru_cache(maxsize=1)
def metadata() -> dict:
    p = MODELS / "metadata.json"
    if not p.exists():
        raise ModelUnavailable("models/metadata.json missing: run `python -m src.models.train`.")
    return json.loads(p.read_text())


@lru_cache(maxsize=None)
def _artifact(file: str):
    p = MODELS / file
    if not p.exists():
        raise ModelUnavailable(f"Model file {file} is missing.")
    return joblib.load(p)


@lru_cache(maxsize=1)
def _panel() -> pd.DataFrame:
    return build_crop_panel(include_future=True)


@lru_cache(maxsize=1)
def _elec() -> pd.DataFrame:
    return build_electricity_table()


def _latest_context_row_ranges() -> dict:
    p = _panel(); h = p[p["year"] <= 2023]
    return {c: (float(h[c].min()), float(h[c].max())) for c in lag_cols()}


def apply_overrides(row: pd.DataFrame, overrides: dict | None) -> tuple[pd.DataFrame, list[str]]:
    """overrides: {context_name: {'pct': -10} or {'delta': +2}}; context_name in CONTEXT_COLS.
    Returns modified row and warnings if a modified value leaves the training range."""
    warns = []
    row = row.copy()
    ranges = _latest_context_row_ranges()
    for name, o in (overrides or {}).items():
        col = f"{name}_lag1"
        if col not in row:
            raise ValueError(f"Unknown input '{name}'. Valid: {CONTEXT_COLS}")
        v = float(row[col].iloc[0])
        if "pct" in o:
            v = v * (1 + float(o["pct"]) / 100.0)
        if "delta" in o:
            v = v + float(o["delta"])
        row[col] = v
        lo, hi = ranges[col]
        if v < lo or v > hi:
            warns.append(f"{name}: scenario value {v:.4g} is outside the observed 2003-2023 range [{lo:.4g}, {hi:.4g}]; "
                         "the model has never seen such values (extrapolation, unreliable).")
    return row, warns


def _predict_row(art_info: dict, row: pd.DataFrame, base_col: str) -> tuple[float, str]:
    if art_info.get("type") == "baseline":
        return float(row[base_col].iloc[0]), art_info["candidate"]
    art = _artifact(art_info["file"])
    return float(art["model"].predict(row)[0]), art["candidate"]


def predict_crop(task: str, crop: str, role: str = "selected", overrides: dict | None = None) -> dict:
    """One-step-ahead forecast (year after the last data year) for a crop. task: yield|production."""
    meta = metadata()[task]
    base_col = "y_lag1" if task == "yield" else "p_lag1"
    target_unit = "kg/feddan" if task == "yield" else "Ton"
    p = _panel()
    last = int(p["year"].max())
    row = p[(p["crop"] == crop) & (p["year"] == last)]
    if row.empty:
        raise ValueError(f"No forecastable history for crop '{crop}' (needs 20+ years of complete data).")
    row, warns = apply_overrides(row.reset_index(drop=True), overrides)
    if role not in meta["artifacts"]:
        raise ValueError(f"Role '{role}' not available for {task}: {list(meta['artifacts'])}")
    info = meta["artifacts"][role]
    val, name = _predict_row(info, row, base_col)
    last_actual = float(row[base_col].iloc[0])
    if overrides and info.get("type") == "baseline":
        warns.append("The declared model is a persistence baseline, which ignores scenario inputs. Use role='sensitivity'.")
    return {"task": task, "crop": crop, "forecast_year": last, "unit": target_unit, "prediction": val,
            "last_actual_year": last - 1, "last_actual_value": last_actual, "model": name, "role": role,
            "model_type": info.get("type"), "validated_as_better_than_baseline": bool(meta["ml_adopted"]) if role == "selected" else False,
            "warnings": warns, "kind": "model prediction (forecast), not an observed value"}


def predict_electricity(target: str, role: str = "selected", overrides: dict | None = None) -> dict:
    """target: total|hydro. One-step-ahead forecast for the year after the last data year (TWh)."""
    meta = metadata()["electricity"][target]
    df = _elec()
    last = int(df["year"].max())
    row = df[df["year"] == last].reset_index(drop=True)
    row, warns = apply_overrides(row, overrides)
    info = meta["artifacts"][role]
    base_col = f"{target}_twh_lag1"
    val, name = _predict_row(info, row, base_col)
    if overrides and info.get("type") == "baseline":
        warns.append("The declared model is a persistence baseline, which ignores scenario inputs. Use role='sensitivity'.")
    return {"task": f"electricity_{target}", "forecast_year": last, "unit": "TWh", "prediction": val,
            "last_actual_year": last - 1, "last_actual_value": float(row[base_col].iloc[0]), "model": name, "role": role,
            "model_type": info.get("type"), "validated_as_better_than_baseline": bool(meta["ml_adopted"]) if role == "selected" else False,
            "warnings": warns, "caveat": meta["caveat"], "kind": "model prediction (forecast), not an observed value"}


def model_summary(task: str) -> dict:
    m = metadata()
    if task in ("yield", "production"):
        d = m[task]
        keep = ["selected", "ml_adopted", "selection_note", "ml_challenger", "best_baseline", "n_rows", "n_crops", "years_used",
                "walk_forward_years", "test_period", "target_definition", "unseen_crop_check", "feature_sets"]
        out = {k: d[k] for k in keep if k in d}
        out["candidates_test_metrics"] = [{k: c[k] for k in ["candidate", "wf_log_rmse", "test_MAE", "test_RMSE", "test_R2", "test_MAPE_pct"]}
                                          for c in d["candidates"]]
        if task == "production":
            out["derived_from_yield"] = d["derived_from_yield"]
        return out
    if task in ("electricity_total", "electricity_hydro"):
        d = m["electricity"][task.split("_")[1]]
        return {**{k: d[k] for k in ["selected", "ml_adopted", "selection_note", "caveat", "n_rows", "years_used", "test_period", "feature_sets"]},
                "candidates_test_metrics": [{k: c[k] for k in ["candidate", "wf_log_rmse", "test_MAE", "test_RMSE", "test_MAPE_pct"]} for c in d["candidates"]]}
    if task == "water_stress":
        return m["water_stress"]
    if task == "irrigation_demand":
        return m["irrigation_demand"]
    raise ValueError("task must be one of: yield, production, electricity_total, electricity_hydro, water_stress, irrigation_demand")
