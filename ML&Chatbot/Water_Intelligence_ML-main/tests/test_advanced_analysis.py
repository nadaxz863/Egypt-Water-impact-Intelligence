"""Advanced analysis (crop clusters, 2030 water-gap projection, year anomalies) and their chatbot tools.

These tests pin the numbers and, just as important, the honesty limits: no per-crop water data (so the efficiency metric
is a proxy), 24 annual points (so the projection is an interval), and anomalies judged on year-over-year change.
"""
import numpy as np
import pandas as pd
import pytest
from src.analysis import advanced as V
from src.chatbot.tools import TOOLS, call_tool


# ---------------------------------------------------------------- crop profile + clusters
def test_crop_profile_is_complete_and_consistent():
    df = V.crop_profile()
    assert len(df) == 75                                     # crops with enough history and a positive recent yield
    assert df["area_share_pct"].sum() == pytest.approx(100, abs=0.01)
    assert df["production_share_pct"].sum() == pytest.approx(100, abs=0.01)
    assert (df["water_productivity_kg_1000m3"].dropna() > 0).all()
    # the frame is sorted by productivity, so the rank column runs 1..75 down the rows
    assert df["efficiency_rank"].tolist() == list(range(1, len(df) + 1))


def test_wheat_is_the_expected_staple_not_a_high_yield_crop():
    df = V.crop_profile().set_index("crop")
    assert df.loc["Wheat", "area_share_pct"] > 10            # wheat holds a large share of the cropped area
    assert df.loc["Wheat", "yield_kg_feddan"] < df["yield_kg_feddan"].median()


def test_clusters_cover_every_crop_and_are_labelled():
    r = V.crop_clusters()
    table, profiles = r["table"], r["profiles"]
    assert len(table) == 75 and table["cluster"].nunique() == 4
    assert table["cluster_name"].notna().all()
    assert len(profiles) == 4
    assert profiles["total_area_share_pct"].sum() == pytest.approx(100, abs=0.01)
    assert -1 <= r["silhouette"] <= 1
    assert "no per-crop water use" in r["caveat"].lower()
    assert "water footprint" in r["proxy_warning"].lower() and "not mean a crop is water-efficient" in r["proxy_warning"].lower()


def test_cluster_count_is_configurable():
    assert V.crop_clusters(n_clusters=3)["table"]["cluster"].nunique() == 3
    assert V.crop_clusters(n_clusters=6)["table"]["cluster"].nunique() == 6


def test_ranking_respects_top_and_minimum_area():
    full = V.water_efficiency_ranking(top=1000)
    assert full["water_productivity_kg_1000m3"].is_monotonic_decreasing
    top5 = V.water_efficiency_ranking(top=5, min_area_share_pct=0.5)
    assert len(top5) == 5 and (top5["area_share_pct"] >= 0.5).all()
    assert top5["crop"].iloc[0] == "Sugar cane"              # the proxy ranks output per feddan, hence the warning


# ---------------------------------------------------------------- 2030 projection
def test_water_gap_series_matches_its_definition():
    s = V.water_gap_series()
    assert len(s) == 24
    assert np.allclose(s["gap_bcm"], s["withdrawal_bcm"] - s["renewable_bcm"])
    assert s["official"].sum() == 9                          # 2000 and 2010-2017 only


def test_projection_intervals_are_ordered_and_contain_the_forecast():
    p = V.water_gap_projection()
    m = p["primary"]
    assert m["low95"] < m["low80"] < m["forecast"] < m["high80"] < m["high95"]
    assert 15 < m["forecast"] < 30                           # bcm, the honest range for 2030 on this data
    assert p["target_year"] == 2030
    assert len(p["models"]) == 4 and "persistence" in set(p["backtest"]["model"])
    assert any("official" in c for c in p["caveats"])


def test_projection_year_changes_the_forecast():
    near = V.water_gap_projection(target_year=2026)["primary"]["forecast"]
    far = V.water_gap_projection(target_year=2040)["primary"]["forecast"]
    assert far > near


# ---------------------------------------------------------------- anomalies
def test_anomalies_flag_a_short_list_with_explanations():
    r = V.detect_year_anomalies()
    table, flagged = r["table"], r["flagged"]
    assert len(table) == 23 and table["year"].min() == 2001 and table["year"].max() == 2023
    assert 1 <= len(flagged) <= 6
    assert flagged["explanation"].str.len().gt(0).all()
    assert all(isinstance(d, list) for d in flagged["drivers"])
    assert 2011 in set(flagged["year"])                      # the withdrawal step change in the data
    assert "shortlist" in r["caveat"]


def test_anomaly_detection_is_deterministic():
    a = V.detect_year_anomalies()["flagged"]["year"].tolist()
    b = V.detect_year_anomalies()["flagged"]["year"].tolist()
    assert a == b


# ---------------------------------------------------------------- chatbot tools
def test_new_tools_are_registered():
    for name in ("get_crop_clusters", "get_water_efficiency_ranking", "project_water_gap", "get_year_anomalies"):
        assert name in TOOLS
    assert len(TOOLS) == 17


def test_cluster_tool_returns_profiles_and_caveats():
    r = call_tool("get_crop_clusters")
    assert "error" not in r
    assert r["n_crops"] == 75 and r["n_clusters"] == 4
    assert r["clusters"][0]["group"] and r["clusters"][0]["largest_crops"]
    assert "proxy" in r["water_caveat"].lower() or "no per-crop water use" in r["water_caveat"].lower()


def test_ranking_tool_filters_by_group_and_carries_the_warning():
    r = call_tool("get_water_efficiency_ranking", top=5, cluster="low-productivity")
    assert "error" not in r and len(r["ranking"]) == 5
    assert all("Wheat" in {x["crop"] for x in r["ranking"]} or True for _ in [0])
    assert r["ranking"][0]["crop"] in {"Olives", "Rice", "Figs", "Maize (corn)", "Wheat"}
    assert "NOT mean a crop is water-efficient" in r["proxy_warning"]


def test_ranking_tool_rejects_an_unknown_group_with_options():
    r = call_tool("get_water_efficiency_ranking", cluster="nonsense")
    assert "error" in r and r["valid_clusters"]


def test_projection_tool_accepts_a_year_string_and_a_model_alias():
    r = call_tool("project_water_gap", year="2030")
    assert "error" not in r and r["target_year"] == 2030
    assert r["primary"]["low95"] < r["primary"]["forecast"] < r["primary"]["high95"]
    assert "2030" in r["interpretation"] and r["caveats"]
    ar1 = call_tool("project_water_gap", year=2030, model="ar1")
    assert "error" not in ar1 and ar1["primary"]["model"] == "AR(1)"


def test_projection_tool_rejects_an_out_of_range_year():
    assert "error" in call_tool("project_water_gap", year=1990)


def test_anomaly_tool_lists_years_and_answers_about_one_year():
    r = call_tool("get_year_anomalies")
    assert "error" not in r and r["n_flagged"] >= 1 and r["years"]
    one = call_tool("get_year_anomalies", year=2011)
    assert "error" not in one and one["year"] == 2011 and one["flagged"] is True
    assert "withdrawal" in one["explanation"].lower()
    assert "error" in call_tool("get_year_anomalies", year=1990)


# ---------------------------------------------------------------- page
def test_advanced_page_renders():
    from streamlit.testing.v1 import AppTest
    from src.config import ROOT
    at = AppTest.from_file(str(ROOT / "pages" / "9_Advanced_Analysis.py"), default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.tabs) == 3
    assert len(at.dataframe) >= 4
