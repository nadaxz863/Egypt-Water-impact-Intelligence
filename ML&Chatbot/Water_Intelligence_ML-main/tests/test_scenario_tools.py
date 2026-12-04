"""The user's scenario question, driven through the tool layer the chatbot actually calls.

"What happens to predicted wheat yield if water availability decreases by 10%?" used to come back as
"the scenario tools are unavailable or encountered an error", because the tool rejected natural wording
(crop='Wheat production', target='wheat_yield', '-10%', alias argument names) with a one-token error the model
could not act on. These tests pin the tolerant behaviour and the structured, honest result.
"""
import pytest
from src.chatbot.tools import call_tool

QUESTION = "What happens to predicted wheat yield if water availability decreases by 10%?"


def _scenario(**kw):
    return call_tool("run_scenario_simulation", **kw)


# ---------------------------------------------------------------- the exact question
def test_the_question_with_the_canonical_arguments():
    r = _scenario(target="yield", crop="Wheat", water_availability_pct=-10)
    assert "error" not in r
    assert r["kind"] == "HYPOTHETICAL SCENARIO" and r["crop"] == "Wheat"
    assert r["unit"] == "kg/feddan" and r["forecast_year"] == 2024
    assert r["baseline"] == pytest.approx(2856.17, abs=0.05)
    assert r["scenario_value"] == pytest.approx(r["baseline"])          # a forest model: same leaf
    assert r["pct_diff"] == pytest.approx(0.0)
    assert r["inputs_used"] == {"water_availability_pct": -10}
    # the honesty notes the answer must contain instead of an "error"
    assert "step function" in r["no_change_note"] and "not evidence that water has no effect" in r["no_change_note"]
    assert r["out_of_range"][0]["input"] == "trwr_per_capita_m3"
    assert "extrapolation" in r["extrapolation_note"]
    assert r["declared_model_is_baseline"] is True and "persistence baseline" in r["declared_model_note"]
    assert "suggested_alternative" in r
    assert "baseline 2856" in r["interpretation"] and "random_forest" in r["interpretation"]


@pytest.mark.parametrize("kwargs", [
    dict(target="yield", crop="Wheat", water_availability_pct=-10),          # canonical
    dict(target="wheat_yield", crop="Wheat", water_availability_pct=-10),    # target with the crop in it
    dict(target="crop yield", crop="wheat", water_availability_pct=-10),     # spaces + lowercase crop
    dict(target="yield", crop="Wheat production", water_availability_pct=-10),   # crop with a task word
    dict(target="yield", crop="wheat yield", water_availability_pct="-10%"),     # percent sign
    dict(target="yield", crop="Wheat", water_availability_pct="-10 percent"),
    dict(target="yield", crop="Wheat", water_change_pct=-10),                # alias argument name
    dict(target="yield", crop="Wheat", water_availability_change_pct=-10),
    dict(target="yield", crop="Wheat", water_availability_pct=10, direction="decrease"),   # "decreases by 10"
    dict(target="yield", crop="Wheat", water_availability_pct=10, direction="انخفاض"),
    dict(target="yield", crop="Wheat", water_availability_pct=-10, year=2024),  # stray extra argument
])
def test_natural_wording_never_returns_an_error(kwargs):
    r = _scenario(**kwargs)
    assert "error" not in r, r
    assert r["crop"] == "Wheat" and r["unit"] == "kg/feddan"
    assert r["inputs_used"] == {"water_availability_pct": -10}
    assert r["baseline"] == pytest.approx(2856.17, abs=0.05)


def test_a_stray_argument_is_reported_not_fatal():
    r = _scenario(target="yield", crop="Wheat", water_availability_pct=-10, year=2024)
    assert r["ignored_arguments"] == ["year"]


def test_an_increase_gives_a_number_and_the_weak_signal_note():
    r = _scenario(target="yield", crop="Wheat", water_availability_pct=10)
    assert r["pct_diff"] == pytest.approx(0.341, abs=0.01)
    assert r["scenario_value"] > r["baseline"]
    assert "under 0.5%" in r["weak_signal_note"]
    assert "not proof that water has no effect" in r["weak_signal_note"]


# ---------------------------------------------------------------- useful errors instead of one-word failures
def test_missing_crop_returns_structured_help():
    r = _scenario(target="yield", water_availability_pct=-10)
    assert "error" in r and "needs a crop" in r["error"]
    assert "Wheat" in r["valid_crops"] and "yield" in r["valid_targets"]
    assert "crop='Wheat'" in r["hint"]


def test_unknown_crop_is_rejected_without_guessing():
    r = _scenario(target="yield", crop="unicorn", water_availability_pct=-10)
    assert "error" in r and "unicorn" in r["error"]
    assert r["valid_crops"], "the model needs the list of real crop names"
    assert "Maize" not in r["error"]          # never silently simulate a different crop


def test_unknown_target_lists_the_valid_ones():
    r = _scenario(target="happiness", crop="Wheat")
    assert "error" in r and "happiness" in r["error"]
    assert set(r["valid_targets"]) == {"yield", "production", "electricity_total", "electricity_hydro",
                                       "water_stress", "irrigation_demand"}


# ---------------------------------------------------------------- other targets still work
def test_water_stress_scenario_is_definition_arithmetic():
    r = _scenario(target="water stress", water_availability_pct=-10)
    assert "error" not in r and r["unit"] == "%"
    assert r["scenario_value"] > r["baseline"]          # less water, same withdrawal -> more stress
    assert "definition arithmetic" in r["interpretation"]


def test_production_and_electricity_targets():
    p = _scenario(target="production", crop="Wheat", water_availability_pct=-10)
    assert "error" not in p and p["unit"] == "Ton"
    e = _scenario(target="electricity", temperature_delta_c=2)
    assert "error" not in e and e["unit"] == "TWh"


def test_irrigation_target_explains_itself():
    r = _scenario(target="irrigation water requirement")
    assert "error" not in r and "constant value" in r["note"]


def test_predict_crop_value_accepts_natural_task_and_crop():
    r = call_tool("predict_crop_value", task="wheat_yield", crop="Wheat production")
    assert "error" not in r and r["kind"].startswith("model prediction")
    bad = call_tool("predict_crop_value", task="yield", crop="unicorn")
    assert "error" in bad and bad["valid_crops"]


def test_call_tool_reports_unknown_tool_and_bad_arguments_clearly():
    assert "error" in call_tool("exec_python", code="import os")
    bad = call_tool("run_scenario_simulation", nonsense_argument=1, target="yield", crop="Wheat")
    assert "error" not in bad and bad["ignored_arguments"] == ["nonsense_argument"]
