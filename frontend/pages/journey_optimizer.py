import streamlit as st

from frontend.components.graph_view import show_graph


def render(controller):
    st.title("Optimizar jornada (algoritmo genético)")
    st.caption("Ordena la visita a varios clientes y regresa al centro de distribución.")

    graph = controller.get_graph()
    clients = controller.list_clients()

    start = st.selectbox("Salida", [n["id"] for n in graph["nodes"]], index=0)
    chosen = st.multiselect("Clientes a visitar", clients, default=clients[:4])

    distance_weight = st.slider("Peso de la distancia", 0.0, 1.0, 0.5, 0.05)
    time_weight = round(1.0 - distance_weight, 2)
    st.write(f"Peso del tiempo: **{time_weight}**")

    c1, c2, c3 = st.columns(3)
    population = c1.number_input("Población", 10, 500, 100, step=10)
    generations = c2.number_input("Generaciones", 10, 1000, 200, step=10)
    mutation = c3.number_input("Mutación", 0.0, 1.0, 0.05, step=0.01)
    seed = st.number_input("Semilla (reproducible)", 0, 100000, 42)

    if st.button("Optimizar"):
        try:
            with st.spinner("Optimizando la jornada..."):
                result = controller.optimize_journey(
                    start, chosen, distance_weight, time_weight,
                    int(population), int(generations), float(mutation), int(seed))
        except ValueError as error:
            st.error(str(error))
            return

        if not result["success"]:
            st.error(result["message"])
            return

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Distancia (km)", round(result["distance_km"], 2))
        m2.metric("Tiempo (min)", round(result["time_min"], 2))
        m3.metric("Fitness", round(result["fitness"], 4))
        m4.metric("Ejecución (ms)", round(result["execution_ms"], 1))

        st.write("**Orden de visita:** " + " → ".join(result["visit_order"]))
        st.write("**Ruta completa:** " + " → ".join(result["full_path"]))
        show_graph(graph, result["full_path"])