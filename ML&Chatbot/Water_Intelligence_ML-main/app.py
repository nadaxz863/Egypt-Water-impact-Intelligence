"""Egypt Water Intelligence - Streamlit entry point (single app, multi-page navigation)."""
import streamlit as st
from src.visualization.ui import sidebar_controls, tr

st.set_page_config(page_title="Egypt Water Intelligence", page_icon="💧", layout="wide")
pages = [
    st.Page("pages/1_Overview.py", title=tr("Overview"), icon="🏠", default=True),
    st.Page("pages/2_Water_Analysis.py", title=tr("Water Analysis"), icon="💧"),
    st.Page("pages/3_Agriculture.py", title=tr("Agriculture"), icon="🌱"),
    st.Page("pages/4_Electricity.py", title=tr("Electricity"), icon="⚡"),
    st.Page("pages/8_Climate_Economy.py", title=tr("Climate & Economy"), icon="🌤️"),
    st.Page("pages/5_Machine_Learning.py", title=tr("Machine Learning"), icon="🧠"),
    st.Page("pages/6_Scenario_Analysis.py", title=tr("Scenario Analysis"), icon="🎛️"),
    st.Page("pages/7_AI_Chatbot.py", title=tr("AI Chatbot"), icon="🤖"),
    st.Page("pages/9_Advanced_Analysis.py", title=tr("Advanced Analysis"), icon="🔬"),
    st.Page("pages/10_Power_BI_Dashboard.py", title=tr("Power BI Dashboard"), icon="📊"),
]
sidebar_controls()
st.navigation(pages).run()
