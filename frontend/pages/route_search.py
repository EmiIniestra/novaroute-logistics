import streamlit as st

from frontend.components.graph_view import show_graph
from frontend.components.metric_cards import show_metric_cards
from frontend.components.result_table import show_result_table


def render(controller):
    st.title("Búsqueda de ruta")
    graph = controller.get_graph()
    ids = [n["id"] for n in graph["nodes"]]

    col1, col2 = st.columns(2)
    start = col1.selectbox("Origen", ids, index=0)
    goal = col2.selectbox("Destino", ids, index=min(8, len(ids) - 1))
    algorithm = st.selectbox("Algoritmo", controller.list_algorithms())
    metric = st.selectbox("Métrica de costo", controller.list_cost_metrics())

    if st.button("Buscar ruta"):
        try:
            result = controller.search_route(algorithm, start, goal, metric)
        except ValueError as error:
            st.error(str(error))
            return
        if result["message"].startswith("PLACEHOLDER"):
            st.warning("Resultado simulado (PLACEHOLDER), no es una ruta real.")
        elif not result["success"]:
            st.error(result["message"])
        show_metric_cards(result)
        show_graph(graph, result["path"])
        show_result_table([result])