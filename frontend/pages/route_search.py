import streamlit as st

from frontend.components.graph_view import show_graph
from frontend.components.metric_cards import show_metric_cards
from frontend.components.result_table import show_result_table
from frontend.theme import page_header, route_chips


def render(controller):
    page_header(
        "Route Search",
        "Finds a path between two points using your selected algorithm and cost metric.",
    )
    graph = controller.get_graph()
    ids = [n["id"] for n in graph["nodes"]]

    with st.form("route_search_form"):
        col1, col2 = st.columns(2)
        start = col1.selectbox("Origin", ids, index=0)
        goal = col2.selectbox("Destination", ids, index=min(8, len(ids) - 1))
        col3, col4 = st.columns(2)
        algorithm = col3.selectbox("Algorithm", controller.list_algorithms())
        metric = col4.selectbox("Cost Metric", controller.list_cost_metrics())
        submitted = st.form_submit_button("Find Route", type="primary")

    if not submitted:
        st.caption("Choose an origin, destination, and algorithm. The route will appear on the map.")
        show_graph(graph)
        return

    try:
        result = controller.search_route(algorithm, start, goal, metric)
    except ValueError as error:
        st.error(str(error))
        return

    if result["message"].startswith("PLACEHOLDER"):
        st.warning("Simulated result (PLACEHOLDER). This is not a real route.")
    elif not result["success"]:
        st.error(result["message"])

    st.subheader("Results")
    show_metric_cards(result)
    if result.get("path"):
        route_chips("Route Found", result["path"])

    st.subheader("Map")
    show_graph(graph, result["path"])

    st.subheader("Details")
    show_result_table([result])
