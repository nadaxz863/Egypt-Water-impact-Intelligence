"""Central paths and constants (all relative to the project root, so it runs anywhere)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
ASSETS = ROOT / "assets"

RAW_FILES = {
    "agriculture": "Agriculture_Clean_General.csv",
    "water": "Water_Clean.csv",
    "climate": "Climate_Cleaned.csv",
    "electricity_sources": "Electricity_sources_clean.csv",
    "electricity_export": "Electricty_export.csv",
    "economic": "Economic_Clean.csv",
}

# Chronological split (documented in reports/model_report.md)
TRAIN_END = 2017      # train: earliest usable year .. 2017
VAL_YEARS = (2018, 2020)   # validation: 2018-2020
TEST_YEARS = (2021, 2023)  # test (most recent): 2021-2023

# Design colours sampled from the Power BI dashboard reference images (single source of truth: src/dashboard/theme.py)
NAVY = "#0A4169"
BLUE = "#08799A"
LIGHT_BLUE = "#7FC2E3"
GOLD = "#E2A33D"
