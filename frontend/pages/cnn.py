import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backend.features.deep_learning.cnn import load_metrics, predict_image
from frontend.theme import INK, LINE, MUTED, SIGNAL, SURFACE, TEXT, page_header

ALLOWED = ["png", "jpg", "jpeg"]
FONT = "Schibsted Grotesk, Segoe UI, sans-serif"


def _confusion_heatmap(matrix, classes):
    fig = go.Figure(go.Heatmap(
        z=matrix, x=classes, y=classes, texttemplate="%{z}",
        colorscale=[[0, "#F4F6F5"], [1, INK]], showscale=False,
        hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>%{z} images<extra></extra>",
        xgap=3, ygap=3,
    ))
    fig.update_layout(
        height=max(320, 70 * len(classes) + 120),
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font=dict(family=FONT, color=TEXT),
        xaxis=dict(title="Predicho", side="bottom", showgrid=False),
        yaxis=dict(title="Real", autorange="reversed", showgrid=False),
    )
    return fig


def _probability_bars(probabilities, predicted):
    series = pd.Series(probabilities).sort_values()
    colors = [SIGNAL if name == predicted else LINE for name in series.index]
    fig = go.Figure(go.Bar(
        x=series.values, y=series.index, orientation="h", marker_color=colors,
        text=[f"{v:.1%}" for v in series.values], textposition="outside",
        textfont=dict(color=MUTED), hoverinfo="skip", cliponaxis=False,
    ))
    fig.update_layout(
        height=max(220, 44 * len(series) + 60),
        margin=dict(l=10, r=40, t=10, b=10),
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font=dict(family=FONT, color=TEXT),
        xaxis=dict(visible=False, range=[0, 1.15]),
        yaxis=dict(showgrid=False),
    )
    return fig


def render(controller):
    page_header(
        "CNN: Package Classification",
        "Computer vision experiment. This module does not participate in route calculations.",
    )

    metrics = load_metrics()
    if metrics is None:
        st.warning("The CNN model has not been trained. Run the training process first.")
        return

    col1, col2, col3 = st.columns(3)
    col1.metric("Accuracy (test)", f'{metrics["test_accuracy"]:.2%}')
    col2.metric("Test Images", f'{metrics["n_test"]:,}')
    col3.metric("Epochs", metrics["epochs"])
    st.info(f'Dataset: {metrics["dataset"]}. Una accuracy alta es esperable en images sintéticas; '
            "it does not guarantee the same results with real-world photographs.")

    st.subheader("Confusion Matrix")
    st.caption("Each row represents the actual class, and each column represents the class predicted by the model.")
    st.plotly_chart(_confusion_heatmap(metrics["confusion_matrix"], metrics["classes"]),
                    use_container_width=True)

    st.subheader("Classify an Image")
    file = st.file_uploader("Upload an image (PNG, JPG, JPEG)", type=ALLOWED)
    if file is None:
        st.info("You have not uploaded an image yet.")
        return

    try:
        result = predict_image(file)
    except (ValueError, FileNotFoundError) as error:
        st.error(str(error))
        return

    img_col, res_col = st.columns([1, 2])
    with img_col:
        st.image(file, width=256)
    with res_col:
        m1, m2 = st.columns(2)
        m1.metric("Predicted Class", str(result["predicted_class"]))
        m2.metric("Confidence", f'{result["confidence"]:.1%}')
        st.plotly_chart(_probability_bars(result["probabilities"], result["predicted_class"]),
                        use_container_width=True)
