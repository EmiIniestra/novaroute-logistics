import plotly.graph_objects as go
import streamlit as st

COLORS = {
    "distribution_center": "#d62728",
    "intersection": "#7f7f7f",
    "client": "#1f77b4",
}
LABELS = {
    "distribution_center": "Centro de distribución",
    "intersection": "Intersección",
    "client": "Cliente",
}


def show_graph(graph, path=None):
    """Dibuja el grafo. Recibe el dict con 'nodes' y 'edges'."""
    nodes = {n["id"]: n for n in graph["nodes"]}
    fig = go.Figure()

    # Conexiones
    for edge in graph["edges"]:
        a, b = nodes[edge["from"]], nodes[edge["to"]]
        fig.add_trace(go.Scatter(
            x=[a["x"], b["x"]], y=[a["y"], b["y"]], mode="lines",
            line=dict(color="#555555", width=1),
            hoverinfo="text",
            text=f'{edge["from"]}-{edge["to"]}: {edge["distance_km"]} km, {edge["time_min"]} min',
            showlegend=False,
        ))

    # Ruta resaltada
    if path and len(path) > 1:
        fig.add_trace(go.Scatter(
            x=[nodes[p]["x"] for p in path], y=[nodes[p]["y"] for p in path],
            mode="lines", line=dict(color="#2ca02c", width=5), name="Ruta",
        ))

    # Nodos por tipo
    for node_type, color in COLORS.items():
        group = [n for n in graph["nodes"] if n["type"] == node_type]
        fig.add_trace(go.Scatter(
            x=[n["x"] for n in group], y=[n["y"] for n in group],
            mode="markers+text", text=[n["id"] for n in group],
            textposition="top center",
            marker=dict(size=16, color=color),
            name=LABELS[node_type],
            hovertext=[n["name"] for n in group], hoverinfo="text",
        ))

    fig.update_layout(height=520, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)