from collections import Counter

import streamlit as st

from frontend.components.graph_view import LABELS, show_graph
from frontend.theme import info_panel, page_header


def render(controller):
    graph = controller.get_graph()
    nodes = graph["nodes"]
    algorithms = controller.list_algorithms()

    page_header(
        "Dashboard",
        f"NovaRoute Logistics overview: simulated city with {len(nodes)} nodes.",
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Nodes", len(nodes))
    col2.metric("Customers", sum(1 for n in nodes if n["type"] == "client"))
    col3.metric("Connections", len(graph["edges"]))
    col4.metric("Algorithms", len(algorithms))

    map_col, side_col = st.columns([5, 2])
    with map_col:
        st.subheader("Network Map")
        show_graph(graph)
    with side_col:
        st.subheader("Network Composition")
        counts = Counter(n["type"] for n in nodes)
        info_panel("Node Types", [(LABELS[t], counts[t]) for t in LABELS if counts[t]])
        info_panel("Algorithms disponibles", [(a, None) for a in algorithms])
