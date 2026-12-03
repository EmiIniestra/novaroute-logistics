import streamlit as st

from frontend.components.result_table import show_result_table


def render(controller):
    st.title("Comparación de algoritmos")
    ids = [n["id"] for n in controller.list_nodes()]

    col1, col2 = st.columns(2)
    start = col1.selectbox("Origen", ids, index=0, key="cmp_start")
    goal = col2.selectbox("Destino", ids, index=min(8, len(ids) - 1), key="cmp_goal")
    metric = st.selectbox("Métrica de costo", controller.list_cost_metrics(), key="cmp_metric")

    if st.button("Comparar"):
        results = []
        for algorithm in controller.list_algorithms():
            try:
                results.append(controller.search_route(algorithm, start, goal, metric))
            except ValueError as error:
                st.warning(f"{algorithm}: {error}")
        if results:
            show_result_table(results)