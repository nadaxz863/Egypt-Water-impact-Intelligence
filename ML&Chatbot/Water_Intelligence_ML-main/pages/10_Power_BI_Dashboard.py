"""Power BI Dashboard - the seven Power BI dashboards rebuilt as interactive Plotly dashboards."""
import streamlit as st
from src.visualization.ui import inject_css
from src.dashboard.views import render

inject_css()
render()
