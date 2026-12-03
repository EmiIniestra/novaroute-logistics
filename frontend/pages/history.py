import pandas as pd
import streamlit as st

from frontend.components.result_table import column_config_for
from frontend.theme import page_header


def render(controller):
    page_header("Search History", "Saved searches, from newest to oldest.")

    if not controller.persistence_available():
        st.warning("MongoDB is unavailable. The application is running in local mode without persistence.")
        return

    limit = st.slider("Number of Results", 5, 50, 20)
    history = controller.get_history(limit)

    if not history:
        st.info("There are no saved results yet. Run a search using BFS or DFS.")
        return

    df = pd.DataFrame(history)
    if "path" in df.columns:
        df["path"] = df["path"].apply(lambda p: " → ".join(p) if isinstance(p, list) else p)
    df = df.drop(columns=["_id"], errors="ignore")
    st.caption(f"Showing {len(df)} results.")
    st.dataframe(df, use_container_width=True, hide_index=True,
                 column_config=column_config_for(df))
