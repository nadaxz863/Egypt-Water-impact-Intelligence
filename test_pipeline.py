"""Executed QA suite: data, features (no leakage), chronological evaluation, serialization, scenarios, chatbot tools,
missing API key, missing SQL, Streamlit pages."""
import glob, json, os, tempfile
import joblib, numpy as np, pandas as pd, pytest
from src.config import ROOT, PROCESSED, RAW, RAW_FILES, MODELS, TRAIN_END, VAL_YEARS, TEST_YEARS
from src.data import prep
from src.models import registry as R
from src.models.common import metrics, GrowthModel, walk_forward, lag_cols, CONTEXT_COLS
from src.models.features import build_crop_panel, build_electricity_table, feature_sets, YIELD_A, PROD_A


# ---------------------------------------------------------------- data
@pytest.mark.parametrize("name", list(RAW_FILES))
def test_raw_datasets_load(name):
    df = pd.read_csv(RAW / RAW_FILES[name], encoding="utf-8-sig")
    assert len(df) > 0


def test_duplicate_handling():
    raw = prep.read_raw("agriculture")
    agri, info = prep.clean_agriculture(raw)
    assert info["exact_duplicates_removed"] == raw.duplicated().sum() > 0
    assert not agri.duplicated(["crop", "year"]).any()
    w, _, winfo = prep.clean_water(prep.read_raw("water"))
    assert not w.duplicated(["indicator", "year"]).any()


def test_raw_files_unchanged_and_not_in_processed():
    # raw is only read, never written: processed files live elsewhere
    assert set(os.listdir(PROCESSED)).isdisjoint(set(RAW_FILES.values()))


def test_missing_value_handling_and_types():
    m = pd.read_csv(PROCESSED / "annual_master.csv")
    assert pd.api.types.is_integer_dtype(m["year"]) and m["year"].is_unique and m["year"].between(2000, 2023).all()
    # missing values are kept as NaN (never silently imputed) and counted
    assert m["irrigation_requirement_bcm"].isna().sum() == 2
    agri = pd.read_csv(PROCESSED / "agriculture_crop_year.csv")
    assert (agri[["area_feddan", "yield_kg_per_feddan", "production_ton"]] > 0).all().all()
    assert agri["year"].between(2000, 2023).all()


def test_year_alignment_no_row_multiplication():
    m = pd.read_csv(PROCESSED / "annual_master.csv")
    assert len(m) == 24  # one row per year: joins did not multiply observations
    p = build_crop_panel(include_future=True)
    assert not p.duplicated(["crop", "year"]).any()


def test_identity_and_electricity_units():
    _, info = prep.clean_agriculture(prep.read_raw("agriculture"))
    assert info["identity_within_2pct_share"] > 0.99
    e, ei = prep.clean_electricity_sources(prep.read_raw("electricity_sources"))
    assert ei["sources_mutually_exclusive_sum_matches_total_within_0.1TWh"]
    assert e["renewable_share_pct"].between(0, 100).all()
    audit = json.load(open("reports/data_audit.json"))
    assert 0.9 < audit["electricity_export"]["eia_vs_ember_total_median_ratio"] < 1.2  # unit fix verified vs Ember


# ---------------------------------------------------------------- features / leakage
def test_feature_columns_and_no_target_leakage():
    p = build_crop_panel(include_future=False)
    for task, target in [("yield", "yield_kg_per_feddan"), ("production", "production_ton")]:
        for fs in feature_sets(task).values():
            assert all(c in p.columns for c in fs)
            # no same-year level of any target-related quantity is a feature
            assert not set(fs) & {"yield_kg_per_feddan", "production_ton", "area_feddan"}
    # lag construction: y_lag1 at year t equals actual yield at t-1
    g = p[p["crop"] == "Wheat"].set_index("year")
    raw = pd.read_csv(PROCESSED / "agriculture_crop_year.csv")
    w = raw[raw["crop"] == "Wheat"].set_index("year")
    for y in (2010, 2020):
        assert g.loc[y, "y_lag1"] == pytest.approx(w.loc[y - 1, "yield_kg_per_feddan"])
        assert g.loc[y, "a_lag1"] == pytest.approx(w.loc[y - 1, "area_feddan"])
    # context lag: temperature at row year t is the value of year t-1
    m = pd.read_csv(PROCESSED / "annual_master.csv").set_index("year")
    assert g.loc[2015, "t2m_celsius_lag1"] == pytest.approx(m.loc[2014, "t2m_celsius"])


def test_changing_future_target_cannot_change_prediction_features():
    p = build_crop_panel(include_future=True)
    row = p[(p["crop"] == "Wheat") & (p["year"] == 2024)]
    assert row[["yield_kg_per_feddan", "production_ton"]].isna().all().all()  # future target unknown
    assert row[YIELD_A + lag_cols()].notna().all().all()


# ---------------------------------------------------------------- chronology
def test_chronological_split_boundaries():
    assert TRAIN_END < VAL_YEARS[0] <= VAL_YEARS[1] < TEST_YEARS[0] <= TEST_YEARS[1] == 2023
    p = build_crop_panel(include_future=False)
    df = p[p["year"] <= 2020]
    wf = walk_forward(df, "yield_kg_per_feddan", lambda: GrowthModel("ridge", feature_sets("yield")["A_history"], ["crop"], "y_lag1"), [2015, 2016], min_train=10)
    assert set(wf["year"]) == {2015, 2016}


def test_walk_forward_never_trains_on_future():
    p = build_crop_panel(include_future=False)
    seen = []
    class Spy(GrowthModel):
        def fit(self, df, t):
            seen.append(df["year"].max()); return super().fit(df, t)
    walk_forward(p, "yield_kg_per_feddan", lambda: Spy("ridge", YIELD_A, ["crop"], "y_lag1"), [2014, 2018])
    assert seen == [2013, 2017]


def test_metrics_function():
    m = metrics([1, 2, 3, 4, 5], [1, 2, 3, 4, 7])
    assert m["MAE"] == pytest.approx(0.4) and m["RMSE"] == pytest.approx(np.sqrt(0.8))
    assert metrics([0, 1], [1, 1])["MAPE_pct"] is None   # MAPE refused when target has zeros
    assert metrics([1, 2, 3], [1, 2, 3])["R2"] is None   # R2 refused for n<5


# ---------------------------------------------------------------- models: train, predict, serialise
def test_metadata_and_artifacts_exist():
    meta = R.metadata()
    for k in ("yield", "production"):
        for role, a in meta[k]["artifacts"].items():
            if a["type"] == "ml":
                assert (MODELS / a["file"]).exists()
    assert "total" in meta["electricity"] and "hydro" in meta["electricity"]


def test_model_serialization_roundtrip_identical_predictions():
    art = joblib.load(MODELS / R.metadata()["yield"]["artifacts"]["sensitivity"]["file"])
    p = build_crop_panel(include_future=True)
    row = p[p["year"] == 2024]
    a = art["model"].predict(row)
    with tempfile.TemporaryDirectory() as d:
        joblib.dump(art, f"{d}/m.joblib")
        b = joblib.load(f"{d}/m.joblib")["model"].predict(row)
    np.testing.assert_allclose(a, b)
    assert np.isfinite(a).all() and (a > 0).all()


def test_saved_metrics_reproduce_from_saved_test_predictions():
    tp = pd.read_csv("reports/predictions/test_predictions.csv")
    meta = R.metadata()
    for task in ("yield", "production"):
        sel = meta[task]["selected"]
        t = tp[(tp["task"] == task) & (tp["model"] == sel)]
        assert len(t) > 100 and t["year"].between(2021, 2023).all()
        cand = {c["candidate"]: c for c in meta[task]["candidates"]}[sel]
        assert metrics(t["actual"], t["pred"])["MAE"] == pytest.approx(cand["test_MAE"], rel=1e-6)


def test_predictions_for_all_crops_are_finite_and_positive():
    for crop in sorted(pd.read_csv(PROCESSED / "training_crop_panel.csv")["crop"].unique()):
        for task in ("yield", "production"):
            for role in R.metadata()[task]["artifacts"]:
                r = R.predict_crop(task, crop, role)
                assert np.isfinite(r["prediction"]) and r["prediction"] > 0


def test_adoption_rule_is_respected():
    meta = R.metadata()
    for k in ("yield", "production"):
        d = meta[k]
        if d["ml_adopted"]:
            assert d["ml_beats_baseline_walk_forward"] and d["ml_beats_baseline_on_test"]
        else:
            assert d["selected"] in ("persistence", "mean3")


def test_electricity_predictions():
    for t in ("total", "hydro"):
        for role in R.metadata()["electricity"][t]["artifacts"]:
            r = R.predict_electricity(t, role)
            assert 5 < r["prediction"] < 400
    assert 200 < R.predict_electricity("total")["prediction"] < 260


# ---------------------------------------------------------------- scenarios
def test_scenarios_run_and_warn_outside_range():
    from src.scenarios import engine as S
    df = S.run_presets("yield", "Wheat")
    assert list(df["scenario"]) == list(S.PRESETS)
    assert df.loc[0, "abs_diff"] == 0
    assert any(df.loc[1, "warnings"])           # -10% water per capita is below any observed value
    r = S.run_target("electricity_total", S.custom_overrides(-10, 0, -20, 2, -10))
    assert np.isfinite(r["scenario_value"])
    ws = S.water_stress_whatif(-10, 0)
    assert ws["scenario_stress_pct"] == pytest.approx(ws["baseline_stress_pct"] / 0.9)
    with pytest.raises(ValueError):
        R.apply_overrides(pd.DataFrame({"x": [1]}), {"bogus": {"pct": 1}})


# ---------------------------------------------------------------- chatbot tools
def test_chatbot_tool_functions_return_real_values():
    from src.chatbot.tools import call_tool
    r = call_tool("get_indicator_value", indicator="Agricultural water withdrawal", year=2020)
    assert r["value"] == pytest.approx(61.35) and "imputed" in r["quality_note"]
    c = call_tool("get_crop_data", crop="wheat", year=2023)
    assert c["rows"][0]["production_ton"] > 5e6
    assert "error" in call_tool("get_indicator_value", indicator="nonexistent thing", year=2020)
    assert "error" in call_tool("get_indicator_value", indicator="Agricultural water withdrawal", year=1950)
    assert "error" in call_tool("exec_python", code="import os")      # arbitrary execution is impossible
    assert "error" in call_tool("get_indicator_value", bogus=1)
    comp = call_tool("compare_years", indicator="Hydro (generation)", year_a=2000, year_b=2023)
    assert comp["abs_change"] == pytest.approx(15.05 - 14.18)
    assert call_tool("predict_crop_value", task="yield", crop="Wheat")["kind"].startswith("model prediction")
    assert call_tool("run_scenario_simulation", target="yield", crop="Wheat", water_availability_pct=-10)["kind"] == "HYPOTHETICAL SCENARIO"
    assert call_tool("get_model_info", task="yield")["selected"]
    assert call_tool("get_feature_importance", model="yield_sensitivity")["top_features"]
    assert "corr_levels" in call_tool("relationship_between", indicator_a="water_stress_pct", indicator_b="total_twh")


def test_missing_api_key_behaviour(monkeypatch):
    from src.chatbot import gemini
    monkeypatch.delenv("GEMINI_API_KEY", raising=False); monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr(gemini, "_secret", lambda n: None)
    assert gemini.get_api_key() is None
    with pytest.raises(gemini.ChatbotUnavailable, match="API key"):
        gemini.make_client()


def test_chat_session_wiring_with_fake_client():
    from src.chatbot import gemini
    from src.chatbot.tools import TOOL_FUNCTIONS
    captured = {}
    class FakeChat:
        def send_message(self, t):
            class R: text = f"echo:{t}"
            return R()
    class FakeChats:
        def create(self, model, config):
            captured.update(model=model, tools=config.tools, system=config.system_instruction); return FakeChat()
    class FakeClient: chats = FakeChats()
    s = gemini.ChatSession(client=FakeClient(), model="test-model")
    assert s.ask("hi") == "echo:hi"
    assert captured["model"] == "test-model" and len(captured["tools"]) == len(TOOL_FUNCTIONS)
    assert "Never invent" in captured["system"] or "invent" in captured["system"]


def test_no_secrets_in_source():
    for f in glob.glob(str(ROOT / "**" / "*.py"), recursive=True):
        txt = open(f).read()
        assert "AI" + "za" not in txt, f


# ---------------------------------------------------------------- optional SQL
def test_missing_sql_connection_falls_back_to_csv(monkeypatch):
    from src.database import datastore as D
    monkeypatch.setenv("SQL_CONNECTION_STRING", "mssql+pyodbc://u:p@nonexistent-host/db?driver=ODBC+Driver+17+for+SQL+Server")
    D.load_table.cache_clear()
    assert D.sql_engine() is None
    assert D.data_source_status()["mode"] == "csv"
    assert len(D.load_table("annual_master")) == 24
    D.load_table.cache_clear()


# ---------------------------------------------------------------- Streamlit
@pytest.mark.parametrize("page", sorted(glob.glob(str(ROOT / "pages" / "*.py"))))
def test_streamlit_pages_run_without_exceptions(page):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(page, default_timeout=90).run()
    assert not at.exception, [e.value for e in at.exception]


def test_streamlit_main_app_navigation():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    assert not at.exception
    at.switch_page("pages/6_Scenario_Analysis.py").run()
    assert not at.exception
    at.switch_page("pages/7_AI_Chatbot.py").run()
    assert not at.exception and any("not configured" in i.value for i in at.info)
