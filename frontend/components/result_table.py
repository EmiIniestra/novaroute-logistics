
import pandas as pd
import streamlit as st

# Etiquetas legibles para las columnas conocidas
_LABELS = {
    "algorithm": "Algoritmo",
    "path": "Ruta",
    "distance_km": "Distancia (km)",
    "time_min": "Tiempo (min)",
    "explored_nodes": "Nodos explorados",
    "execution_ms": "Cálculo (ms)",
}

_FORMATS = {
    "distance_km": "%.1f",
    "time_min": "%.0f",
    "explored_nodes": "%d",
    "execution_ms": "%.2f",
}


def _column_config(df):
    config = {}

    for col in df.columns:
        label = _LABELS.get(
            col,
            str(col).replace("_", " ").capitalize()
        )

        if col in _FORMATS and pd.api.types.is_numeric_dtype(df[col]):
            config[col] = st.column_config.NumberColumn(
                label,
                format=_FORMATS[col]
            )
        elif col == "path":
            config[col] = st.column_config.TextColumn(
                label,
                width="large"
            )
        else:
            config[col] = st.column_config.Column(label)

    return config


# Función que necesita history.py
def column_config_for(df):
    return _column_config(df)


# Función utilizada por route_comparison.py y route_search.py
def show_result_table(results):
    """Recibe una lista de resultados en formato de diccionarios."""

    df = pd.DataFrame(results)

    if df.empty:
        st.info("Todavía no hay resultados para mostrar.")
        return

    if "path" in df.columns:
        df["path"] = df["path"].apply(
            lambda p: " → ".join(p) if isinstance(p, (list, tuple)) else str(p)
        )

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
        column_config=column_config_for(df),
    )
