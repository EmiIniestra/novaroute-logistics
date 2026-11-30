import streamlit as st


def show_graph_placeholder(nodes, path=None):
    st.info("PLACEHOLDER - aquí irá el grafo interactivo (Plotly, más adelante).")
    st.write(f"Nodos en el grafo: {len(nodes)}")
    if path:
        st.write("Ruta resaltada: " + " → ".join(path))