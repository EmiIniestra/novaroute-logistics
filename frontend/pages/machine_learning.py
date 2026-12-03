import json

import streamlit as st

from frontend.services import ml_service


def render(controller):
    st.title("Machine Learning: predicción de tiempo")
    st.caption("Usa los modelos ya entrenados del módulo de Ricardo. No se reentrena nada aquí.")

    if not ml_service.is_available():
        st.error(f"Módulo ML no disponible: {ml_service.get_error()}")
        return

    ids = [n["id"] for n in controller.list_nodes()]

    tab1, tab2, tab3 = st.tabs(["Predicción", "Métricas", "Cluster"])

    with tab1:
        try:
            models = ml_service.list_models()
        except Exception as error:
            st.error(str(error))
            return
        if not models:
            st.warning("No hay modelos guardados.")
            return
        supervised = [m for m in models if m in ("knn", "decision_tree", "random_forest")]

        c1, c2 = st.columns(2)
        origin = c1.selectbox("Origen", ids, index=0, key="ml_o")
        destination = c2.selectbox("Destino", ids, index=min(8, len(ids) - 1), key="ml_d")
        c3, c4 = st.columns(2)
        hour = c3.slider("Hora de salida", 0, 23, 9)
        day = c4.selectbox("Día de la semana (0 = lunes)", list(range(7)))
        c5, c6 = st.columns(2)
        traffic = c5.selectbox("Tráfico", ml_service.traffic_levels())
        weather = c6.selectbox("Clima", ml_service.weather_types())
        c7, c8 = st.columns(2)
        count = c7.number_input("Cantidad de paquetes", 1, 50, 2)
        weight = c8.number_input("Peso total (kg)", 0.1, 500.0, 4.5)
        model_name = st.selectbox("Modelo", supervised)

        if st.button("Predecir tiempo"):
            try:
                features, result = ml_service.predict_time(
                    origin, destination, hour, day, traffic, weather,
                    int(count), float(weight), model_name)
                st.success(f'{result["model"]}: {result["predicted_time_min"]:.2f} min')
                st.subheader("Comparación de modelos")
                st.dataframe(ml_service.predict_all(features))
            except (ValueError, FileNotFoundError) as error:
                st.error(str(error))

    with tab2:
        try:
            st.dataframe(ml_service.metrics_table())
        except Exception as error:
            st.error(str(error))

    with tab3:
        try:
            st.subheader("Resumen K-Means / PCA")
            st.json(ml_service.clustering_results())
        except Exception as error:
            st.error(str(error))

        st.subheader("Asignar perfil a una jornada")
        st.caption("Pega la jornada como JSON con los campos que pide el módulo ML.")
        text = st.text_area("Jornada (JSON)", value="{}")
        if st.button("Asignar cluster"):
            try:
                result = ml_service.assign_cluster(json.loads(text))
                st.success(f'Perfil: {result["profile_name"]}')
                st.write("Coordenadas PCA:", result["pca_coordinates"])
            except json.JSONDecodeError:
                st.error("JSON inválido")
            except (ValueError, FileNotFoundError) as error:
                st.error(str(error))
