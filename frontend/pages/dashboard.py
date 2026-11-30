import streamlit as st

from frontend.components.graph_view import show_graph_placeholder


def render(controller):
    st.title("Dashboard")
    st.write("Resumen de NovaRoute Logistics (ciudad simulada de 15 nodos).")
    nodes = controller.list_nodes()
    col1, col2, col3 = st.columns(3)
    col1.metric("Nodos", len(nodes))
    col2.metric("Clientes", sum(1 for n in nodes if n["type"] == "client"))
    col3.metric("Algoritmos", len(controller.list_algorithms()))
    show_graph_placeholder(nodes)