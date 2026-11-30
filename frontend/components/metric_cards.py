import streamlit as st


def show_metric_cards(result):
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Distancia (km)", result["distance_km"])
    col2.metric("Tiempo (min)", result["time_min"])
    col3.metric("Nodos explorados", result["explored_nodes"])
    col4.metric("Ejecución (ms)", round(result["execution_ms"], 2))