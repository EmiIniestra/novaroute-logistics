import pandas as pd
import streamlit as st


def render(controller):
    st.title("Historial de resultados")

    if not controller.persistence_available():
        st.warning("MongoDB no está disponible. La aplicación funciona en modo local, sin persistencia.")
        return

    limit = st.slider("Cantidad de resultados", 5, 50, 20)
    history = controller.get_history(limit)

    if not history:
        st.info("Todavía no hay resultados guardados. Haz una búsqueda con BFS o DFS.")
        return

    df = pd.DataFrame(history)
    if "path" in df.columns:
        df["path"] = df["path"].apply(lambda p: " → ".join(p) if isinstance(p, list) else p)
    df = df.drop(columns=["_id"], errors="ignore")
    st.dataframe(df, use_container_width=True)