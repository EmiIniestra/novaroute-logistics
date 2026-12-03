import sys
from pathlib import Path

# Permite importar "backend" y "frontend" al ejecutar desde cualquier carpeta
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from backend.controllers.route_controller import RouteController
from frontend.pages import (cnn, dashboard, history, journey_optimizer,
                            machine_learning, route_comparison, route_search)

st.set_page_config(page_title="NovaRoute Logistics", layout="wide")


@st.cache_resource
def get_controller():
    return RouteController()


controller = get_controller()

PAGES = {
    "Dashboard": dashboard,
    "Búsqueda de ruta": route_search,
    "Comparación": route_comparison,
    "Optimizar jornada": journey_optimizer,
    "Machine Learning": machine_learning,
    "Historial": history,
    "CNN": cnn,
}

st.sidebar.title("NovaRoute Logistics")
choice = st.sidebar.radio("Navegación", list(PAGES.keys()))
PAGES[choice].render(controller)