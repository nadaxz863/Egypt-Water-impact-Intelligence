"""Streamlit-cached data accessors (models are loaded once, never retrained in the app)."""
import streamlit as st
from src.database.datastore import load_table
from src.analysis import analytics as A
from src.models import registry as R


@st.cache_data(show_spinner=False)
def table(name):
    return load_table(name)


@st.cache_data(show_spinner=False)
def indicators():
    return A.indicator_table()


@st.cache_data(show_spinner=False)
def meta():
    return R.metadata()


@st.cache_data(show_spinner=False)
def test_predictions():
    import pandas as pd
    from src.config import REPORTS
    return pd.read_csv(REPORTS / "predictions" / "test_predictions.csv")


@st.cache_data(show_spinner=False)
def importance(kind="permutation"):
    import pandas as pd
    from src.config import REPORTS
    p = REPORTS / ("feature_importance_permutation.csv" if kind == "permutation" else "feature_importance_shap.csv")
    return pd.read_csv(p) if p.exists() else None


# --- advanced analysis (crop clusters, 2030 gap projection, year anomalies) ---
@st.cache_data(show_spinner=False)
def crop_clusters(n_clusters: int = 4):
    from src.analysis import advanced as V
    return V.crop_clusters(n_clusters)


@st.cache_data(show_spinner=False)
def water_gap_projection(target_year: int = 2030):
    from src.analysis import advanced as V
    return V.water_gap_projection(target_year)


@st.cache_data(show_spinner=False)
def year_anomalies():
    from src.analysis import advanced as V
    return V.detect_year_anomalies()
