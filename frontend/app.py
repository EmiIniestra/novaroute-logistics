import sys
from pathlib import Path

# Allow backend and frontend imports when running from any working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from backend.controllers.route_controller import RouteController
from frontend.pages import (
    cnn,
    dashboard,
    history,
    journey_optimizer,
    machine_learning,
    route_comparison,
    route_search,
)
from frontend.theme import inject_theme, sidebar_brand

st.set_page_config(
    page_title="NovaRoute Logistics",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_theme()


@st.cache_resource
def get_controller():
    """Create and cache the route controller."""
    return RouteController()


controller = get_controller()

PAGES = {
    "Dashboard": dashboard,
    "Route Search": route_search,
    "Route Comparison": route_comparison,
    "Journey Optimizer": journey_optimizer,
    "Machine Learning": machine_learning,
    "History": history,
    "CNN": cnn,
}

sidebar_brand()
selected_page = st.sidebar.radio("Navigation", list(PAGES.keys()))
PAGES[selected_page].render(controller)
