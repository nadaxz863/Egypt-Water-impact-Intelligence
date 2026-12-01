"""Power BI dashboard: numerical reconciliation with the reference images + page smoke tests."""
import subprocess, sys
import pytest
from src.dashboard.data import build_annual
from src.dashboard.metrics import kpis, temp_rise, sector_shares
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def a():
    return build_annual()


def test_validation_report_all_match():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "validate_dashboard.py")], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout[-2000:]


def test_year_filter_changes_kpis(a):
    assert kpis(a, "water", 2010)[0].text != kpis(a, "water")[0].text
    assert kpis(a, "water", "All")[0].text == kpis(a, "water", 2023)[0].text


def test_sector_shares_sum_to_100(a):
    assert abs(sector_shares(a, 2005).sum() - 100) < 1e-9


def test_no_duplicated_facts_inflate_sums(a):
    # raw FAOSTAT export holds duplicated rows; the de-duplicated sum must be the one used
    assert 98.3e6 < a.loc[2023, "crop_output_t"] < 98.4e6


def test_power_bi_page_and_internal_nav_run():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "pages" / "10_Power_BI_Dashboard.py"), default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    for key in ["water", "agriculture", "energy", "climate", "economy", "trade", "ai"]:
        at.button(key=f"pbi_nav_{key}").click().run()
        assert not at.exception, (key, [e.value for e in at.exception])
        assert at.session_state["pbi_dash"] == key
    at.session_state["pbi_year"] = 2010
    at.button(key="pbi_nav_overview").click().run()
    assert not at.exception
