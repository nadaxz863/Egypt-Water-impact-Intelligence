"""Data access layer. CSV is the default and always-available source.

Optional SQL Server: set secrets/env `SQL_CONNECTION_STRING` (SQLAlchemy URL, e.g.
`mssql+pyodbc://user:pass@host/db?driver=ODBC+Driver+17+for+SQL+Server`). If reachable and the
expected views exist (see sql/views_for_app.sql) they are used; ANY failure falls back to the CSVs,
so the app never depends on a live database.
"""
from __future__ import annotations
import os
from functools import lru_cache
import pandas as pd
from src.config import PROCESSED

TABLES = {  # logical name -> (csv file, optional SQL view name)
    "annual_master": ("annual_master.csv", "vw_annual_master"),
    "agriculture": ("agriculture_crop_year.csv", "vw_agriculture_crop_year"),
    "water_long": ("water_long.csv", "vw_water_long"),
    "climate": ("climate.csv", "vw_climate"),
    "electricity_sources": ("electricity_sources_wide.csv", "vw_electricity_sources"),
    "electricity_export": ("electricity_export_long.csv", "vw_electricity_export"),
    "economic_long": ("economic_long.csv", "vw_economic_long"),
    "catalog": ("indicator_catalog.csv", None),
}


def _secret(name: str):
    val = os.environ.get(name)
    if val:
        return val
    try:  # Streamlit secrets (only when running inside Streamlit)
        import streamlit as st
        return st.secrets.get(name)
    except Exception:
        return None


def sql_engine():
    """Return a SQLAlchemy engine or None (not configured / driver missing / unreachable)."""
    url = _secret("SQL_CONNECTION_STRING")
    if not url:
        return None
    try:
        from sqlalchemy import create_engine, text
        eng = create_engine(url, connect_args={"timeout": 5} if "pyodbc" in url else {})
        with eng.connect() as c:
            c.execute(text("SELECT 1"))
        return eng
    except Exception:
        return None


@lru_cache(maxsize=None)
def load_table(name: str) -> pd.DataFrame:
    csv, view = TABLES[name]
    eng = sql_engine() if view else None
    if eng is not None:
        try:
            return pd.read_sql(f"SELECT * FROM {view}", eng)
        except Exception:
            pass
    return pd.read_csv(PROCESSED / csv)


def data_source_status() -> dict:
    eng = sql_engine()
    return {"mode": "sql" if eng is not None else "csv",
            "sql_configured": bool(_secret("SQL_CONNECTION_STRING")),
            "message": ("Connected to SQL Server (views)." if eng is not None else
                        "Using the cleaned CSV datasets (no live SQL connection required).")}
