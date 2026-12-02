# VOLTEX AI — Main Streamlit App
import streamlit as st
import sys
import os

# Fix import path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

st.set_page_config(
    page_title="VOLTEX AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.sidebar.title("⚡ VOLTEX AI")
st.sidebar.markdown("Vehicle Optimization & Load Transfer using Explainable AI")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Go to:",
    ["🏠 Dashboard", "🔧 Load Optimizer", "📊 Route Analyzer", "📋 Reports"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("**VOLTEX AI v1.0**")

if page == "🏠 Dashboard":
    exec(open("app/pages/dashboard.py", encoding="utf-8").read())
    show()

elif page == "🔧 Load Optimizer":
    exec(open("app/pages/load_optimizer.py", encoding="utf-8").read())
    show()


elif page == "📊 Route Analyzer":
    exec(open(
        "app/pages/route_analyzer.py",
        encoding="utf-8"
    ).read())
    show()

elif page == "📋 Reports":
    exec(open(
        "app/pages/reports.py",
        encoding="utf-8"
    ).read())
    show()
