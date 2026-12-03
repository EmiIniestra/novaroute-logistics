import streamlit as st


def _num(value, decimals=1):
    """Formatea números con separador de miles; deja intacto lo que no sea número."""
    try:
        return f"{float(value):,.{decimals}f}"
    except (TypeError, ValueError):
        return str(value)


def show_metric_cards(result):
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Distancia", f"{_num(result['distance_km'])} km")
    col2.metric("Tiempo estimado", f"{_num(result['time_min'], 0)} min")
    col3.metric(
        "Nodos explorados", f"{int(result['explored_nodes']):,}",
        help="Cuántos puntos del mapa revisó el algoritmo antes de encontrar la ruta.",
    )
    col4.metric(
        "Tiempo de cálculo", f"{_num(result['execution_ms'], 2)} ms",
        help="Lo que tardó el algoritmo en calcular la ruta.",
    )
