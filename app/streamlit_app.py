# VOLTEX AI — Main Streamlit App

import streamlit as st
import sys
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]
PAGES_DIR = BASE_DIR / "app" / "pages"

# Fix import path
sys.path.insert(0, str(BASE_DIR))

# Page configuration
st.set_page_config(
    page_title="VOLTEX AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Sidebar
st.sidebar.title("⚡ VOLTEX AI")
st.sidebar.markdown(
    "Vehicle Optimization & Load Transfer using Explainable AI"
)
st.sidebar.markdown("---")

# Page selection
pages = {
    "📊 Dashboard": "dashboard.py",
    "🔧 Load Optimizer": "load_optimizer.py",
    "📈 Route Analyzer": "route_analyzer.py",
    "📋 Reports": "reports.py"
}

page = st.sidebar.radio("Go to:", list(pages.keys()))

st.sidebar.markdown("---")
st.sidebar.markdown("**VOLTEX AI v1.0**")


# Page loader
def load_page(filename):
    page_path = PAGES_DIR / filename

    if not page_path.exists():
        st.error(f"Page not found: {filename}")
        return

    namespace = {"__file__": str(page_path)}

    code = compile(
        page_path.read_text(encoding="utf-8"),
        str(page_path),
        "exec"
    )

    exec(code, namespace)

    show_function = namespace.get("show")

    if callable(show_function):
        show_function()
    else:
        st.error(f"The show() function is missing in {filename}")


# Display selected page
load_page(pages[page])