"""Scenario engine. Every output is a HYPOTHETICAL model-based simulation, not proven causal impact."""
from __future__ import annotations
import pandas as pd
from src.analysis.analytics import get_series
from src.models import registry as R

DISCLAIMER = ("Hypothetical model-based simulation. It shows how a trained statistical model's output changes when its "
              "lagged inputs are changed; it is NOT evidence of a causal impact. Inputs act through last-year values.")

# input name -> kind of change. 'water availability' uses renewable water per capita (the only time-varying availability metric).
PRESETS = {
    "Normal conditions": {},
    "Reduced water availability": {"trwr_per_capita_m3": {"pct": -10}, "agri_withdrawal_bcm": {"pct": -10}},
    "Reduced rainfall": {"tp": {"pct": -20}},
    "Increased temperature": {"t2m_celsius": {"delta": 2.0}},
    "Combined water and climate stress": {"trwr_per_capita_m3": {"pct": -10}, "agri_withdrawal_bcm": {"pct": -10},
                                          "tp": {"pct": -20}, "t2m_celsius": {"delta": 2.0}, "swvl1": {"pct": -10}},
}


def custom_overrides(water_availability_pct=0.0, agri_withdrawal_pct=0.0, rainfall_pct=0.0, temperature_delta_c=0.0,
                     soil_moisture_pct=0.0) -> dict:
    o = {}
    if water_availability_pct: o["trwr_per_capita_m3"] = {"pct": water_availability_pct}
    if agri_withdrawal_pct: o["agri_withdrawal_bcm"] = {"pct": agri_withdrawal_pct}
    if rainfall_pct: o["tp"] = {"pct": rainfall_pct}
    if temperature_delta_c: o["t2m_celsius"] = {"delta": temperature_delta_c}
    if soil_moisture_pct: o["swvl1"] = {"pct": soil_moisture_pct}
    return o


def _row(base, scen, label, unit, warns):
    d = scen - base
    return {"scenario": label, "baseline": base, "scenario_value": scen, "abs_diff": d,
            "pct_diff": (d / base * 100) if base else None, "unit": unit, "warnings": warns}


def run_target(target: str, overrides: dict, crop: str | None = None, label: str = "Custom") -> dict:
    """target: yield | production | electricity_total | electricity_hydro. Uses the 'sensitivity' (context-aware) model."""
    if target in ("yield", "production"):
        if not crop:
            raise ValueError("crop is required")
        b = R.predict_crop(target, crop, "sensitivity")
        s = R.predict_crop(target, crop, "sensitivity", overrides)
        name = f"{target} of {crop}"
    else:
        t = target.split("_")[1]
        b = R.predict_electricity(t, "sensitivity")
        s = R.predict_electricity(t, "sensitivity", overrides)
        name = f"{t} electricity generation"
    r = _row(b["prediction"], s["prediction"], label, b["unit"], s["warnings"])
    meta = R.metadata()
    cand = meta[target] if target in ("yield", "production") else meta["electricity"][target.split("_")[1]]
    r.update({"target": name, "forecast_year": b["forecast_year"], "model": s["model"], "overrides": overrides,
              "declared_model_is_baseline": not cand["ml_adopted"], "disclaimer": DISCLAIMER})
    r["reliability_note"] = (
        "The declared model for this target is a baseline; the context-aware model used here is NOT validated as better, "
        "so differences are small/illustrative." if r["declared_model_is_baseline"] else
        "Context-aware model; effect sizes remain model sensitivities, not causal estimates.")
    return r


def run_presets(target: str, crop: str | None = None) -> pd.DataFrame:
    rows = [run_target(target, ov, crop, name) for name, ov in PRESETS.items()]
    return pd.DataFrame(rows)


def water_stress_whatif(water_availability_pct=0.0, withdrawal_pct=0.0) -> dict:
    """Arithmetic of the indicator's definition (stress = withdrawal / available resources x 100), not a forecast."""
    s = get_series("SDG 6.4.2. Water Stress", "water")
    base = float(s["value"].iloc[-1]); year = int(s["year"].iloc[-1])
    scen = base * (1 + withdrawal_pct / 100) / (1 + water_availability_pct / 100)
    return {"baseline_year": year, "baseline_stress_pct": base, "scenario_stress_pct": scen,
            "abs_diff": scen - base, "unit": "%", "method": "definition arithmetic: stress scales with withdrawal and inversely with available resources",
            "caveat": "Baseline value is constant 2017-2023 and derived from imputed withdrawals. Not a validated forecast.",
            "disclaimer": DISCLAIMER}


def irrigation_whatif(irrigated_area_pct=0.0) -> dict:
    s = get_series("Irrigation water requirement", "water")
    base = float(s["value"].iloc[-1])
    scen = base * (1 + irrigated_area_pct / 100)
    return {"baseline_year": int(s["year"].iloc[-1]), "baseline_bcm": base, "scenario_bcm": scen, "abs_diff": scen - base,
            "unit": "10^9 m3/year", "method": "proportional to irrigated area (assumption)",
            "caveat": "The data hold one constant value, so climate effects on irrigation demand cannot be estimated. "
                      "This is simple arithmetic under the stated assumption.", "disclaimer": DISCLAIMER}
