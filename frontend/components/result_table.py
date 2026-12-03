import pandas as pd
import streamlit as st


def show_result_table(results):
    """Recibe una lista de resultados (diccionarios del contrato)."""
    df = pd.DataFrame(results)
    if "path" in df.columns:
        df["path"] = df["path"].apply(lambda p: " → ".join(p))
    st.dataframe(df, use_container_width=True)