"""Controlled tool functions the chatbot may call. No arbitrary code execution, no file/network access.
Every function returns plain JSON-serialisable data labelled as actual / prediction / scenario."""
from __future__ import annotations
import difflib
import math
import re
from typing import Optional
import pandas as pd
from src.analysis import analytics as A
from src.models import registry as R
from src.scenarios import engine as S
from src.database.datastore import load_table


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, float):
        return None if math.isnan(o) or math.isinf(o) else round(o, 6)
    if hasattr(o, "item"):
        return _clean(o.item())
    return o


def _err(msg, **kw):
    return {"error": msg, **kw}


# ---------------------------------------------------------------- tolerant arguments
# The model phrases things naturally ("wheat yield", "-10%", "decrease by 10", "crop_yield"). These helpers accept
# that wording instead of failing with a cryptic message the model cannot act on.
VALID_TARGETS = ("yield", "production", "electricity_total", "electricity_hydro", "water_stress", "irrigation_demand")

# checked in order: the first keyword found decides the target
_TARGET_SYNONYMS = (
    ("water_stress", ("water stress", "water_stress", "stress")),
    ("irrigation_demand", ("irrigation", "water demand", "irrigated")),
    ("electricity_hydro", ("hydro",)),
    ("electricity_total", ("electricity", "generation", "power", "twh")),
    ("production", ("production", "output", "tonne", "ton")),
    ("yield", ("yield", "productivity", "feddan")),
)

_COMMON_CROPS = ("Wheat", "Rice", "Maize", "Barley", "Sugar beet", "Sugar cane", "Cotton", "Potatoes", "Tomatoes",
                 "Onions", "Grapes", "Dates", "Citrus", "Clover", "Sorghum", "Sesame", "Groundnuts")
_CROP_NOISE = {"yield", "production", "prod", "crop", "of", "the", "for", "predicted", "forecast", "kg", "feddan",
               "ton", "tons", "tonnes", "value", "change"}

_WATER_KEYS = ("water_availability_change_pct", "water_availability_pct", "water_change_pct", "water_pct",
               "change_in_water_availability_pct", "water_availability_change", "water_availability",
               "water_decrease_pct", "water_reduction_pct", "renewable_water_pct")
_WITHDRAWAL_KEYS = ("agricultural_withdrawal_pct", "agri_withdrawal_pct", "agri_water_withdrawal_pct",
                    "agriculture_withdrawal_pct", "water_withdrawal_pct", "withdrawal_pct", "irrigation_withdrawal_pct")
_RAIN_KEYS = ("rainfall_pct", "rainfall_change_pct", "precipitation_pct", "rain_pct", "tp_pct")
_TEMP_KEYS = ("temperature_delta_c", "temperature_change_c", "temperature_increase_c", "delta_temperature_c",
              "temp_delta_c", "temperature_change", "temperature_c")
_SOIL_KEYS = ("soil_moisture_pct", "soil_moisture_change_pct", "soil_moisture")
_DOWN_WORDS = ("decrease", "decreased", "decreases", "drop", "lower", "less", "reduction", "reduce", "fall",
               "decline", "down", "negative", "\u0646\u0642\u0635", "\u0627\u0646\u062e\u0641\u0627\u0636", "\u0623\u0642\u0644")
_UP_WORDS = ("increase", "increased", "increases", "rise", "higher", "more", "up", "positive", "\u0632\u064a\u0627\u062f\u0629", "\u0627\u0631\u062a\u0641\u0627\u0639")


def normalise_target(target) -> Optional[str]:
    """Map natural target wording (crop_yield, wheat yield, hydroelectric, stress...) to a supported target."""
    if target is None:
        return None
    text = str(target).strip().lower().replace("-", "_").replace("/", "_")
    if not text:
        return None
    if text in VALID_TARGETS:
        return text
    flat = text.replace("_", " ")
    for canonical, words in _TARGET_SYNONYMS:
        if any(w in flat for w in words):
            return canonical
    return None


def _close_enough(candidate: str, crop: str) -> bool:
    """A fuzzy crop match is only trusted when the words really look alike (never turn 'unicorn' into 'Maize')."""
    c, k = candidate.strip().lower(), crop.strip().lower()
    return c == k or c in k or k in c or difflib.SequenceMatcher(None, c, k).ratio() >= 0.8


def normalise_crop(name) -> Optional[str]:
    """Return the dataset crop name for natural wording ('Wheat production', 'wheat yield', 'wheat'), or None."""
    if name is None:
        return None
    raw = str(name).strip()
    if not raw:
        return None
    words = [w for w in re.split(r"[\s_/,]+", raw.lower()) if w and w not in _CROP_NOISE]
    tries = [raw]
    if words and " ".join(words) != raw.lower():
        tries.append(" ".join(words))
    if words:
        tries.append(words[0])
    for candidate in tries:
        matches = [c for c in A.match_crop(candidate) if _close_enough(candidate, c)]
        if matches:
            exact = [c for c in matches if c.lower() == candidate.lower()]
            return (exact or matches)[0]
    return None


def _crop_hints() -> list[str]:
    crops = A.crop_list()
    lower = {c.lower(): c for c in crops}
    hints = [lower[c.lower()] for c in _COMMON_CROPS if c.lower() in lower]
    return hints or crops[:10]


def _num(value, default: float = 0.0) -> float:
    """Accept -10, '-10%', '-10 percent', '10 degrees', 'none'."""
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().lower().replace(",", "")
    for junk in ("%", "percent", "degrees", "degree", "celsius", "\u00b0c", "degc", "c", "by"):
        text = text.replace(junk, "")
    try:
        return float(text.strip())
    except ValueError:
        found = re.search(r"[-+]?\d*\.?\d+", text)
        return float(found.group()) if found else default


def _apply_direction(value: float, direction) -> float:
    """'decreases by 10' arrives as +10 plus a direction word: make it -10."""
    if not direction or value < 0:
        return value
    text = str(direction).strip().lower()
    if any(w in text for w in _DOWN_WORDS):
        return -abs(value)
    if any(w in text for w in _UP_WORDS):
        return abs(value)
    return value


def _pick(explicit, extra: dict, keys: tuple[str, ...], default: float = 0.0) -> float:
    """Use the named argument when given, otherwise the first recognised alias in the extra arguments."""
    if explicit is not None:
        return _num(explicit, default)
    for key in keys:
        if key in extra and extra[key] is not None:
            return _num(extra[key], default)
    return default


def _used_inputs(inputs: dict, keys=None) -> dict:
    keys = keys if keys is not None else tuple(inputs)
    return {k: inputs[k] for k in keys if inputs.get(k)}


def _interpret(out: dict) -> str:
    """One sentence the model can quote, so it never has to invent an explanation."""
    base, scen = out.get("baseline"), out.get("scenario_value")
    if base is None or scen is None:
        return ""
    unit = out.get("unit") or ""
    name = out.get("target") or "scenario"
    text = f"{name}: baseline {base:.4g} {unit} -> scenario {scen:.4g} {unit}"
    pct = out.get("pct_diff")
    if pct is not None:
        text += f" ({pct:+.3f}%)"
    if out.get("forecast_year"):
        text += f", year {out['forecast_year']}"
    if out.get("model"):
        text += f", model {out['model']}"
    text += "."
    if out.get("no_change_note"):
        text += " The prediction is unchanged from the baseline."
    elif out.get("weak_signal_note"):
        text += " The change is tiny (under 0.5%)."
    if out.get("extrapolation_note"):
        text += " Some changed inputs leave the range the model was trained on (extrapolation, unreliable)."
    return text


def _finish_scenario(out: dict, extra: Optional[dict] = None) -> dict:
    """Add the honesty notes (no change / weak signal / out of range / baseline model) and a one-line reading."""
    warnings = list(out.get("warnings") or [])
    pct = out.get("pct_diff")
    model_name = str(out.get("model") or "").lower()
    step_model = any(k in model_name for k in ("forest", "tree", "boost", "xgb", "lightgbm", "hist"))

    if pct is not None and abs(pct) < 1e-9:
        if out.get("note"):
            pass                                   # already explained by the caller
        elif not out.get("inputs_used"):
            out["note"] = "No input was changed, so the scenario equals the baseline."
        else:
            out["no_change_note"] = (
                "The scenario value equals the baseline. The model used here is a tree/forest model, whose response to an "
                "input is a step function, so a small change can fall in the same leaf and leave the prediction identical. "
                "That is not evidence that water has no effect." if step_model else
                "The scenario value equals the baseline, so this input does not move this model's prediction "
                "(the input is unused or its effect is below the model's resolution).")
    elif pct is not None and abs(pct) < 0.5:
        out["weak_signal_note"] = (
            "The model's response is tiny (under 0.5%). That reflects weak signal in this small, partly imputed dataset; "
            "it is not proof that water has no effect.")

    out_of_range = []
    for w in warnings:
        m = re.search(r"^(\w+): scenario value ([\d.eE+-]+) is outside the observed [\d-]+ range \[([\d.eE+-]+), ([\d.eE+-]+)\]", w)
        if m:
            out_of_range.append({"input": m.group(1), "scenario_value": float(m.group(2)),
                                 "observed_min": float(m.group(3)), "observed_max": float(m.group(4))})
    if out_of_range:
        out["out_of_range"] = out_of_range
        out["extrapolation_note"] = ("At least one changed input leaves the range the model was trained on, so this result is an "
                                     "extrapolation and should not be read as a reliable estimate.")
    if out.get("declared_model_is_baseline"):
        out["declared_model_note"] = ("The declared model for this target is a persistence baseline (ML was not adopted); the "
                                       "context-aware model used here is not validated as better, so the difference is illustrative.")
    if out.get("no_change_note") and out_of_range and out.get("inputs_used"):
        out["suggested_alternative"] = ("For a definition-based estimate use target='water_stress' (stress = withdrawal / availability); "
                                         "for a model-based one, try a change that stays inside the observed range shown in out_of_range.")
    if extra:
        out["ignored_arguments"] = sorted(extra)
    out["interpretation"] = _interpret(out)
    return out


def search_indicators(query: str, dataset: Optional[str] = None) -> dict:
    """Find indicator names in the project datasets. dataset is optional: water, economic, electricity_sources,
    electricity_export, climate. Always call this first when unsure about an exact indicator name."""
    df = A.find_indicators(query, dataset)
    out = []
    for _, r in df.iterrows():
        s = A.get_series(r["indicator"], r["dataset"])
        out.append({"dataset": r["dataset"], "indicator": r["indicator"], "unit": s["unit"].iloc[0],
                    "years": [int(s.year.min()), int(s.year.max())], "n_obs": int(len(s))})
    return _clean({"kind": "catalog lookup", "matches": out})


def get_indicator_value(indicator: str, year: int, dataset: Optional[str] = None) -> dict:
    """Actual historical value of one indicator in one year (exact indicator name from search_indicators)."""
    s = A.get_series(indicator, dataset)
    if s.empty:
        return _err(f"Indicator '{indicator}' not found.", suggestions=A.find_indicators(indicator).to_dict("records"))
    r = s[s["year"] == int(year)]
    if r.empty:
        return _err(f"No value for {indicator} in {year}.", available_years=[int(s.year.min()), int(s.year.max())])
    r = r.iloc[0]
    out = {"kind": "historical actual value", "indicator": indicator, "dataset": r["dataset"], "year": int(year),
           "value": r["value"], "unit": r["unit"], "source_file": r["source"], "quality_note": r["quality_note"]}
    if s["value"].nunique() == 1 and len(s) > 2:
        out["warning"] = "This indicator has the same value in every year (static/carried forward), so it does not vary over time."
    return _clean(out)


def get_indicator_series(indicator: str, start_year: int = 2000, end_year: int = 2023, dataset: Optional[str] = None) -> dict:
    """Actual historical time series of an indicator between two years, with a simple linear trend."""
    s = A.get_series(indicator, dataset)
    if s.empty:
        return _err(f"Indicator '{indicator}' not found.", suggestions=A.find_indicators(indicator).to_dict("records"))
    s = s[(s.year >= start_year) & (s.year <= end_year)]
    if s.empty:
        return _err("No data in that range.")
    return _clean({"kind": "historical actual series", "indicator": indicator, "dataset": s["dataset"].iloc[0], "unit": s["unit"].iloc[0],
                   "source_file": s["source"].iloc[0], "values": dict(zip(s.year.astype(int), s.value)),
                   "trend": A.trend(s), "quality_notes": sorted(set(s["quality_note"]) - {""})})


def compare_years(indicator: str, year_a: int, year_b: int, dataset: Optional[str] = None) -> dict:
    """Compare an actual indicator between two years (absolute and percent change)."""
    a = get_indicator_value(indicator, year_a, dataset); b = get_indicator_value(indicator, year_b, dataset)
    if "error" in a or "error" in b:
        return _err("Could not retrieve both years.", a=a, b=b)
    d = b["value"] - a["value"]
    return _clean({"kind": "historical comparison", "indicator": indicator, "unit": a["unit"], "year_a": year_a, "value_a": a["value"],
                   "year_b": year_b, "value_b": b["value"], "abs_change": d, "pct_change": d / a["value"] * 100 if a["value"] else None,
                   "source_file": a["source_file"]})


def list_crops(search: str = "") -> dict:
    """List crop names available in the agriculture dataset (optionally filtered by text)."""
    crops = A.match_crop(search) if search else A.crop_list()
    return {"kind": "catalog lookup", "n": len(crops), "crops": crops[:80]}


def get_crop_data(crop: str, year: Optional[int] = None) -> dict:
    """Actual historical area harvested (feddan), yield (kg/feddan) and production (Ton) for a crop (all years or one year)."""
    m = A.match_crop(crop)
    if not m:
        return _err(f"Crop '{crop}' not found.", hint="use list_crops")
    if len(m) > 1 and crop.lower() not in [x.lower() for x in m]:
        return _err("Ambiguous crop name.", candidates=m)
    s = A.crop_series(m[0])
    if year is not None:
        s = s[s["year"] == int(year)]
        if s.empty:
            return _err(f"No data for {m[0]} in {year}.")
    return _clean({"kind": "historical actual values", "crop": m[0], "source_file": A.SOURCE_FILE["agriculture"],
                   "rows": [{"year": int(r.year), "area_feddan": r.area_feddan, "yield_kg_per_feddan": r.yield_kg_per_feddan,
                             "production_ton": r.production_ton, "flag": r.production_flag} for r in s.itertuples()]})


def predict_crop_value(task: str = "yield", crop: str = "", model_role: str = "selected") -> dict:
    """Validated forecast for the first year after the data (2024) for a crop. task: 'yield' or 'production'.
    crop: English dataset crop name such as 'Wheat' ('wheat yield' or 'Wheat production' also work).
    model_role: 'selected' (declared model), 'challenger' (best ML model) or 'sensitivity'. This is a prediction, not an actual value."""
    try:
        tgt = normalise_target(task) or "yield"
        if tgt not in ("yield", "production"):
            return _err(f"Unknown task {task!r}.", valid_tasks=["yield", "production"])
        m = normalise_crop(crop)
        if not m:
            return _err(f"Crop {crop!r} not found in the datasets.", valid_crops=_crop_hints(),
                        hint="Pass the English dataset crop name, for example crop='Wheat'.")
        out = R.predict_crop(tgt, m, model_role)
        out["evaluation"] = R.model_summary(tgt)["selection_note"]
        return _clean(out)
    except Exception as e:
        return _err(str(e))


def predict_electricity_generation(target: str = "total", model_role: str = "selected") -> dict:
    """Forecast for 2024 of electricity generation in TWh. target: 'total' or 'hydro'. This is a prediction, not an actual value."""
    try:
        tgt = normalise_target(target) or "total"
        tgt = {"electricity_total": "total", "electricity_hydro": "hydro"}.get(tgt, tgt)
        if tgt not in ("total", "hydro"):
            return _err(f"Unknown target {target!r}.", valid_targets=["total", "hydro"])
        out = R.predict_electricity(tgt, model_role)
        out["evaluation"] = R.model_summary(f"electricity_{tgt}")["selection_note"]
        return _clean(out)
    except Exception as e:
        return _err(str(e))


def run_scenario_simulation(target: str, crop: Optional[str] = None, water_availability_pct: Optional[float] = None,
                            agri_withdrawal_pct: Optional[float] = None, rainfall_pct: Optional[float] = None,
                            temperature_delta_c: Optional[float] = None, soil_moisture_pct: Optional[float] = None,
                            direction: Optional[str] = None, **extra) -> dict:
    """HYPOTHETICAL scenario: change model inputs and compare the forecast with the baseline (same forecast year).
    target: 'yield' or 'production' (then crop is required, English name such as 'Wheat'), 'electricity_total',
    'electricity_hydro', 'water_stress', 'irrigation_demand'. Natural wording like 'wheat_yield' is accepted.
    Percent changes are numbers where -10 means a 10% DECREASE and +10 an increase; '-10%' or 10 with
    direction='decrease' also work. temperature_delta_c is in degrees C.
    Returns baseline vs scenario value, abs and percent difference, out-of-range (extrapolation) warnings, a
    weak-signal / no-change note, the model's reliability notes and a one-line interpretation. Model-based, not causal."""
    try:
        tgt = normalise_target(target)
        if tgt is None:
            return _err(f"Unknown scenario target {target!r}.", valid_targets=list(VALID_TARGETS),
                        hint="Use target='yield' or 'production' with crop='Wheat', or 'electricity_total', "
                             "'electricity_hydro', 'water_stress', 'irrigation_demand'.")

        inputs = {"water_availability_pct": _pick(water_availability_pct, extra, _WATER_KEYS),
                  "agri_withdrawal_pct": _pick(agri_withdrawal_pct, extra, _WITHDRAWAL_KEYS),
                  "rainfall_pct": _pick(rainfall_pct, extra, _RAIN_KEYS),
                  "temperature_delta_c": _pick(temperature_delta_c, extra, _TEMP_KEYS),
                  "soil_moisture_pct": _pick(soil_moisture_pct, extra, _SOIL_KEYS)}
        # 'water availability decreases by 10%' can arrive as +10 plus the word 'decrease'
        inputs["water_availability_pct"] = _apply_direction(inputs["water_availability_pct"], direction)
        for key in set(_WATER_KEYS + _WITHDRAWAL_KEYS + _RAIN_KEYS + _TEMP_KEYS + _SOIL_KEYS):
            extra.pop(key, None)

        if tgt == "water_stress":
            w = S.water_stress_whatif(inputs["water_availability_pct"], inputs["agri_withdrawal_pct"])
            base = w["baseline_stress_pct"]
            out = _clean({"kind": "HYPOTHETICAL SCENARIO", "target": "water stress (% of freshwater withdrawn)",
                          "baseline_year": w["baseline_year"], "forecast_year": w["baseline_year"],
                          "baseline": base, "scenario_value": w["scenario_stress_pct"], "abs_diff": w["abs_diff"],
                          "pct_diff": (w["abs_diff"] / base * 100) if base else None, "unit": w["unit"],
                          "warnings": [], "method": w["method"], "caveat": w["caveat"], "model": "definition arithmetic (no model)",
                          "disclaimer": w["disclaimer"], "inputs_used": _used_inputs(inputs)})
            return _finish_scenario(out, extra)

        if tgt == "irrigation_demand":
            w = S.irrigation_whatif(0.0)
            base = w["baseline_bcm"]
            out = _clean({"kind": "HYPOTHETICAL SCENARIO", "target": "irrigation water requirement",
                          "baseline_year": w["baseline_year"], "forecast_year": w["baseline_year"],
                          "baseline": base, "scenario_value": w["scenario_bcm"], "abs_diff": w["abs_diff"],
                          "pct_diff": (w["abs_diff"] / base * 100) if base else None, "unit": w["unit"],
                          "warnings": [], "method": w["method"], "caveat": w["caveat"], "model": "definition arithmetic (no model)",
                          "disclaimer": w["disclaimer"], "inputs_used": {},
                          "note": "Irrigation demand is one constant value in the data, so this is simple arithmetic under a stated "
                                  "assumption; the other inputs cannot be applied to it."})
            return _finish_scenario(out, extra)

        crop_name = crop if crop is not None else extra.pop("crop_name", None)
        name = normalise_crop(crop_name) if crop_name else None
        if crop_name and name is None:
            return _err(f"Crop {crop_name!r} not found in the datasets.", valid_crops=_crop_hints(),
                        hint="Pass the English dataset crop name, for example crop='Wheat'.")
        if tgt in ("yield", "production") and not name:
            return _err(f"target={tgt!r} needs a crop.", valid_crops=_crop_hints(), valid_targets=list(VALID_TARGETS),
                        hint="Call again with crop='Wheat' (English dataset crop name).")

        ov = S.custom_overrides(inputs["water_availability_pct"], inputs["agri_withdrawal_pct"], inputs["rainfall_pct"],
                                inputs["temperature_delta_c"], inputs["soil_moisture_pct"])
        out = _clean({"kind": "HYPOTHETICAL SCENARIO", **S.run_target(tgt, ov, name, "Custom scenario")})
        out["crop"] = name
        out["inputs_used"] = _used_inputs(inputs, tuple(k for k, v in {"water_availability_pct": "trwr_per_capita_m3",
                                                                     "agri_withdrawal_pct": "agri_withdrawal_bcm",
                                                                     "rainfall_pct": "tp",
                                                                     "temperature_delta_c": "t2m_celsius",
                                                                     "soil_moisture_pct": "swvl1"}.items()
                                                          if v in ov))
        if not ov:
            out["note"] = "No input was changed, so this is the plain baseline forecast."
        return _finish_scenario(out, extra)
    except Exception as e:
        return _err(f"Scenario simulation failed: {e}", valid_targets=list(VALID_TARGETS),
                    hint="Check target and crop; report this message if it persists.")


def get_model_info(task: str) -> dict:
    """Evaluation details of a model: task in yield, production, electricity_total, electricity_hydro, water_stress, irrigation_demand.
    Includes selected model, metrics, test period and whether ML was adopted."""
    try:
        return _clean({"kind": "model evaluation info", **R.model_summary(task)})
    except Exception as e:
        return _err(str(e))


def get_feature_importance(model: str = "yield_sensitivity", top: int = 8) -> dict:
    """Permutation feature importance (increase in error when a feature is shuffled on test years).
    model examples: yield_sensitivity, yield_challenger, production_sensitivity, production_challenger, electricity_total_selected."""
    from src.config import REPORTS
    p = REPORTS / "feature_importance_permutation.csv"
    if not p.exists():
        return _err("Feature importance file not found.")
    df = pd.read_csv(p)
    d = df[df["model"] == model]
    if d.empty:
        return _err("Unknown model.", available=sorted(df["model"].unique()))
    return _clean({"kind": "model explanation", "model": model, "metric": "permutation importance on 2021-2023 test years (higher = more used)",
                   "top_features": d.sort_values("importance", ascending=False).head(top)[["feature", "importance"]].to_dict("records")})


def relationship_between(indicator_a: str, indicator_b: str) -> dict:
    """Correlation (levels and year-to-year changes) between two annual project indicators.
    Use master-table names: water_stress_pct, agri_withdrawal_bcm, total_withdrawal_bcm, trwr_per_capita_m3, total_twh, Hydro,
    renewable_share_pct, tp, t2m_celsius, swvl1, gdp_per_capita_usd, population, food_production_index."""
    cols = list(load_table("annual_master").columns)
    for c in (indicator_a, indicator_b):
        if c not in cols:
            return _err(f"Unknown column '{c}'.", valid=cols)
    c = A.correlation([indicator_a, indicator_b])
    return _clean({"kind": "statistical association (NOT causation)", "n_years": c["n_years"],
                   "corr_levels": float(c["levels"].iloc[0, 1]), "corr_year_to_year_changes": float(c["first_differences"].iloc[0, 1]),
                   "note": c["note"]})


def crop_vs_water(crop: str) -> dict:
    """Relationship between a crop's yield/production and agricultural water withdrawal over official-data years (correlation only)."""
    m = A.match_crop(crop)
    if not m:
        return _err("Crop not found.")
    s = A.crop_series(m[0]).merge(load_table("annual_master")[["year", "agri_withdrawal_bcm", "water_withdrawal_official"]], on="year")
    off = s[s["water_withdrawal_official"] == True]
    def c(df, col):
        return float(df[col].corr(df["agri_withdrawal_bcm"])) if len(df) > 3 else None
    return _clean({"kind": "statistical association (NOT causation)", "crop": m[0],
                   "corr_yield_vs_agri_withdrawal_all_years": c(s, "yield_kg_per_feddan"),
                   "corr_production_vs_agri_withdrawal_all_years": c(s, "production_ton"),
                   "corr_yield_vs_agri_withdrawal_official_years_only": c(off, "yield_kg_per_feddan"),
                   "n_official_years": int(len(off)),
                   "note": "Withdrawal values are imputed in 2001-2009 and 2018-2023; official years are 2000 and 2010-2017 only."})





def get_crop_clusters(n_clusters: int = 4) -> dict:
    """Exploratory groups of the crops, from the same 2000-2023 data: land productivity (kg per feddan), scale (area),
    yield stability and yield growth. Use this for questions like 'which crops are similar', 'which group is Wheat in',
    'where does our production sit'. Returns the cluster profiles with example crops, a separation score and the caveat
    that the data have no per-crop water use."""
    try:
        from src.analysis import advanced as V
        r = V.crop_clusters(int(_num(n_clusters, 4)))
        profiles = r.get("profiles")
        if profiles is None or profiles.empty:
            return _err("Crop clustering produced no groups.")
        clusters = []
        for row in profiles.to_dict("records"):
            clusters.append({"cluster": int(row["cluster"]), "group": row["group"], "n_crops": int(row["n_crops"]),
                             "median_yield_kg_feddan": row["median_yield_kg_feddan"],
                             "median_area_feddan": row["median_area_feddan"],
                             "area_share_pct": row["total_area_share_pct"],
                             "yield_growth_pct_per_year": row["mean_growth_pct_per_year"],
                             "yield_variability_cv_pct": row["mean_yield_cv_pct"],
                             "largest_crops": row["examples"]})
        return _clean({"kind": "exploratory crop clustering (unsupervised, project data only)",
                       "n_crops": int(len(r["table"])), "n_clusters": int(len(profiles)),
                       "separation_silhouette": r["silhouette"], "clusters": clusters,
                       "note": r["note"], "water_caveat": r["caveat"]})
    except Exception as e:
        return _err(f"Crop clustering failed: {e}")


def get_water_efficiency_ranking(top: int = 10, cluster: Optional[str] = None,
                                 min_area_share_pct: float = 0.5) -> dict:
    """Rank crops by the water-efficiency PROXY: kg of output per 1000 m3 of water allocated to the crop by its share of
    harvested area. cluster is optional: a cluster number or part of a group name (e.g. 'high-productivity').
    Always repeat the proxy_warning in your answer: this ranks output per feddan, NOT water requirement, so a crop high in
    the list is not necessarily water-efficient."""
    try:
        from src.analysis import advanced as V
        table = V.crop_clusters()["table"]
        keep = None
        if cluster not in (None, "", "all"):
            text = str(cluster).strip().lower()
            match = table[table["cluster_name"].str.lower().str.contains(text, regex=False)]
            if match.empty and text.isdigit():
                match = table[table["cluster"] == int(text)]
            if match.empty:
                return _err(f"No crop cluster matches {cluster!r}.",
                            valid_clusters=sorted(table["cluster_name"].unique()))
            keep = set(match["crop"])
        limit = max(int(_num(top, 10)), 1)
        # rank the whole field first, then filter by group, then cut: otherwise a cluster filter can only ever return
        # crops that were already in the overall top-N
        ranking = V.water_efficiency_ranking(top=10_000, min_area_share_pct=_num(min_area_share_pct, 0.5))
        if keep is not None:
            ranking = ranking[ranking["crop"].isin(keep)]
        ranking = ranking.head(limit)
        return _clean({"kind": "water-efficiency proxy ranking (historical actuals)",
                       "metric": "kg of output per 1000 m3 of water allocated by harvested-area share",
                       "ranking": ranking.to_dict("records"),
                       "proxy_warning": V.PROXY_WARNING, "water_caveat": V.CAVEAT_NO_CROP_WATER})
    except Exception as e:
        return _err(f"Water-efficiency ranking failed: {e}")


def project_water_gap(year: int = 2030, model: Optional[str] = None) -> dict:
    """Project the physical water gap (total withdrawal minus renewable resources, bcm) to a future year.
    model: 'trend' (default), 'ar1' or 'drift'; omit it unless the user asks for a specific method.
    Returns the point forecast with 80% and 95% intervals, the other models for comparison, the backtest against
    persistence, and the caveats (24 annual points, withdrawal official only in 2000 and 2010-2017)."""
    try:
        from src.analysis import advanced as V
        target = int(_num(year, V.TARGET_YEAR))
        if not 2024 <= target <= 2060:
            return _err(f"Projection year {target} is outside the supported range (2024-2060).")
        r = V.water_gap_projection(target_year=target)
        models = r["models"]
        primary = r["primary"]
        picked = primary
        if model not in (None, ""):
            text = str(model).strip().lower()
            alias = {"ar": "ar(1)", "ar1": "ar(1)", "random_walk": "random walk", "drift": "random walk",
                     "linear": "linear trend", "trend": "linear trend"}.get(text, text)
            found = models[models["model"].str.lower().str.contains(alias, regex=False)]
            if found.empty:
                return _err(f"Unknown model {model!r}.", valid_models=sorted(models["model"].unique()))
            primary = found.iloc[0].to_dict()
        return _clean({"kind": "model projection (not an observation)",
                       "target_year": target,
                       "primary": {k: primary[k] for k in ("model", "fit_on", "forecast", "low80", "high80",
                                                           "low95", "high95")},
                       "requested_model": model or "default (trend on official withdrawal years)",
                       "last_observed": {"year": r["last_year"], "gap_bcm": r["last_gap_bcm"]},
                       "renewable_bcm": r["renewable_bcm"],
                       "projected_withdrawal_bcm": r["projected_withdrawal_bcm"],
                       "models": models[["model", "fit_on", "forecast", "low80", "high80", "low95", "high95"]].to_dict("records"),
                       "backtest_vs_persistence": r["backtest"].to_dict("records"),
                       "interpretation": (f"Water gap {target}: {primary['forecast']:.1f} bcm "
                                          f"(80% interval {primary['low80']:.1f}-{primary['high80']:.1f}, "
                                          f"95% interval {primary['low95']:.1f}-{primary['high95']:.1f}), "
                                          f"against {r['last_gap_bcm']:.1f} bcm in {r['last_year']}."),
                       "caveats": r["caveats"]})
    except Exception as e:
        return _err(f"Water-gap projection failed: {e}")


def get_year_anomalies(year: Optional[int] = None, top: int = 4) -> dict:
    """Unusual years in the annual data, judged on year-over-year change (robust z-scores + Isolation Forest), with the
    indicators that moved. year: optional single year to inspect (e.g. 2011). Use this for 'which years were unusual',
    'was 2011 strange', 'when did electricity or inflation jump'."""
    try:
        from src.analysis import advanced as V
        r = V.detect_year_anomalies()
        table = r["table"]
        if year not in (None, ""):
            target = int(_num(year, 0))
            row = table[table["year"] == target]
            if row.empty:
                return _err(f"Year {target} is outside the data (2001-2023).",
                            available_years=[int(table["year"].min()), int(table["year"].max())])
            record = row.iloc[0].to_dict()
            return _clean({"kind": "year anomaly check (exploratory)", "year": target,
                           "flagged": bool(record["flagged"]), "n_extreme_indicators": record["n_extreme"],
                           "explanation": record["explanation"], "drivers": record["drivers"],
                           "data_flag_note": record["data_flag_note"], "caveat": r["caveat"]})
        flagged = r["flagged"].head(max(int(_num(top, 4)), 1))
        return _clean({"kind": "year anomalies (exploratory)",
                       "n_flagged": int(len(r["flagged"])),
                       "years": [{"year": int(x["year"]), "explanation": x["explanation"],
                                  "n_extreme_indicators": int(x["n_extreme"]),
                                  "data_flag_note": x["data_flag_note"]} for x in flagged.to_dict("records")],
                       "caveat": r["caveat"]})
    except Exception as e:
        return _err(f"Anomaly detection failed: {e}")


TOOL_FUNCTIONS = [search_indicators, get_indicator_value, get_indicator_series, compare_years, list_crops, get_crop_data,
                  predict_crop_value, predict_electricity_generation, run_scenario_simulation, get_model_info,
                  get_feature_importance, relationship_between, crop_vs_water, get_crop_clusters,
                  get_water_efficiency_ranking, project_water_gap, get_year_anomalies]
TOOLS = {f.__name__: f for f in TOOL_FUNCTIONS}


def call_tool(name: str, **kwargs) -> dict:
    """Whitelisted dispatcher (used by tests and the no-LLM 'direct tools' panel)."""
    if name not in TOOLS:
        return _err(f"Unknown tool '{name}'.", allowed=list(TOOLS))
    try:
        return TOOLS[name](**kwargs)
    except TypeError as e:
        return _err(f"Bad arguments for {name}: {e}", hint="Check the argument names in the tool description.")
    except Exception as e:
        return _err(f"{name} failed: {e}")
