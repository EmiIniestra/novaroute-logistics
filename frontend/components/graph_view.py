import plotly.graph_objects as go
import streamlit as st

from frontend.theme import INK, LINE, MUTED, SIGNAL, SURFACE, TEXT

# Cada tipo de nodo tiene color, forma y tamaño propios para distinguirlos
# sin depender solo del color.
NODE_STYLE = {
    "distribution_center": dict(color=INK, symbol="square", size=20),
    "client": dict(color="#1F7A8C", symbol="circle", size=15),
    "intersection": dict(color="#B7C2BF", symbol="circle", size=9),
}
LABELS = {
    "distribution_center": "Centro de distribución",
    "intersection": "Intersección",
    "client": "Cliente",
}
FONT = "Schibsted Grotesk, Segoe UI, sans-serif"


def show_graph(graph, path=None):
    """Dibuja el grafo. Recibe el dict con 'nodes' y 'edges'."""
    nodes = {n["id"]: n for n in graph["nodes"]}
    fig = go.Figure()

    # Conexiones: una sola traza con todas las aristas (más ligera)
    ex, ey = [], []
    mx, my, mtext = [], [], []
    for edge in graph["edges"]:
        a, b = nodes[edge["from"]], nodes[edge["to"]]
        ex += [a["x"], b["x"], None]
        ey += [a["y"], b["y"], None]
        mx.append((a["x"] + b["x"]) / 2)
        my.append((a["y"] + b["y"]) / 2)
        mtext.append(
            f'{edge["from"]} → {edge["to"]}<br>'
            f'{edge["distance_km"]} km · {edge["time_min"]} min'
        )
    fig.add_trace(go.Scatter(
        x=ex, y=ey, mode="lines", hoverinfo="skip", showlegend=False,
        line=dict(color=LINE, width=1.5),
    ))
    # Puntos invisibles en el centro de cada arista para poder ver su detalle al pasar el cursor
    fig.add_trace(go.Scatter(
        x=mx, y=my, mode="markers", hoverinfo="text", hovertext=mtext,
        marker=dict(size=14, color="rgba(0,0,0,0)"), showlegend=False,
    ))

    # Ruta resaltada: halo claro + trazo principal
    if path and len(path) > 1:
        px = [nodes[p]["x"] for p in path]
        py = [nodes[p]["y"] for p in path]
        fig.add_trace(go.Scatter(
            x=px, y=py, mode="lines", hoverinfo="skip", showlegend=False,
            line=dict(color="rgba(196,127,10,0.22)", width=14),
        ))
        fig.add_trace(go.Scatter(
            x=px, y=py, mode="lines", hoverinfo="skip", name="Ruta",
            line=dict(color=SIGNAL, width=4),
        ))

    # Nodos por tipo
    for node_type, style in NODE_STYLE.items():
        group = [n for n in graph["nodes"] if n["type"] == node_type]
        if not group:
            continue
        fig.add_trace(go.Scatter(
            x=[n["x"] for n in group], y=[n["y"] for n in group],
            mode="markers+text", text=[n["id"] for n in group],
            textposition="top center",
            textfont=dict(size=11, color=MUTED, family=FONT),
            marker=dict(
                size=style["size"], color=style["color"], symbol=style["symbol"],
                line=dict(color=SURFACE, width=2),
            ),
            name=LABELS[node_type],
            hovertext=[n["name"] for n in group], hoverinfo="text",
        ))

    # Origen y destino de la ruta, marcados con un anillo
    if path and len(path) > 1:
        for node_id, label in ((path[0], "Origen"), (path[-1], "Destino")):
            n = nodes[node_id]
            fig.add_trace(go.Scatter(
                x=[n["x"]], y=[n["y"]], mode="markers", name=label,
                hovertext=f'{label}: {n["name"]}', hoverinfo="text",
                marker=dict(size=26, color="rgba(0,0,0,0)",
                            line=dict(color=SIGNAL, width=3)),
                showlegend=False,
            ))

    fig.update_layout(
        height=540, margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font=dict(family=FONT, color=TEXT),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor=INK, font=dict(color="#FFFFFF", family=FONT, size=13),
                        bordercolor=INK),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False, scaleanchor="x", scaleratio=1),
    )
    st.plotly_chart(fig, use_container_width=True)
