import streamlit as st

from frontend.components.graph_view import show_graph


def render(controller):
    st.title("Dashboard")
    st.write("Resumen de NovaRoute Logistics (ciudad simulada de 15 nodos).")
    graph = controller.get_graph()
    nodes = graph["nodes"]
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Nodos", len(nodes))
    col2.metric("Clientes", sum(1 for n in nodes if n["type"] == "client"))
    col3.metric("Conexiones", len(graph["edges"]))
    col4.metric("Algoritmos", len(controller.list_algorithms()))
    show_graph(graph)