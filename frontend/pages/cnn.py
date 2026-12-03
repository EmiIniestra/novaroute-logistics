import pandas as pd
import streamlit as st

from backend.features.deep_learning.cnn import load_metrics, predict_image

ALLOWED = ["png", "jpg", "jpeg"]


def render(controller):
    st.title("CNN: clasificación de paquetes")
    st.caption("Experimento complementario de visión artificial. No participa en el cálculo de rutas.")

    metrics = load_metrics()
    if metrics is None:
        st.warning("Modelo CNN no entrenado. Ejecuta el entrenamiento primero.")
        return

    col1, col2, col3 = st.columns(3)
    col1.metric("Accuracy (test)", f'{metrics["test_accuracy"]:.2%}')
    col2.metric("Imágenes de test", metrics["n_test"])
    col3.metric("Épocas", metrics["epochs"])
    st.info(f'Dataset: {metrics["dataset"]}. Una accuracy alta es esperable en imágenes sintéticas; '
            "no garantiza el mismo resultado con fotografías reales.")

    st.subheader("Matriz de confusión (filas = real, columnas = predicho)")
    st.dataframe(pd.DataFrame(metrics["confusion_matrix"],
                              index=metrics["classes"], columns=metrics["classes"]))

    st.subheader("Clasificar una imagen")
    file = st.file_uploader("Sube una imagen (png, jpg, jpeg)", type=ALLOWED)
    if file is None:
        st.info("Aún no has subido ninguna imagen.")
        return

    st.image(file, width=256)
    try:
        result = predict_image(file)
    except ValueError as error:
        st.error(str(error))
        return
    except FileNotFoundError as error:
        st.error(str(error))
        return

    st.success(f'Clase predicha: **{result["predicted_class"]}** '
               f'(confianza {result["confidence"]:.1%})')
    st.bar_chart(pd.Series(result["probabilities"]))