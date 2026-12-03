import streamlit as st

from frontend.components.graph_view import show_graph
from frontend.theme import page_header, route_chips


def render(controller):
    page_header(
        "Optimize Delivery Route",
        "Genetic algorithm: optimizes the visit order for multiple customers and returns to the distribution center.",
    )

    graph = controller.get_graph()
    clients = controller.list_clients()

    st.subheader("Delivery Route")
    c_start, c_clients = st.columns([1, 2])
    start = c_start.selectbox("Starting Point", [n["id"] for n in graph["nodes"]], index=0)
    chosen = c_clients.multiselect("Customers to Visit", clients, default=clients[:4])

    st.subheader("Optimization Priorities")
    distance_weight = st.slider("Distance Weight", 0.0, 1.0, 0.5, 0.05)
    time_weight = round(1.0 - distance_weight, 2)
    st.caption(f"Time Weight: **{time_weight}**. The two weights always add up to 1.")

    with st.expander("Genetic Algorithm Parameters"):
        c1, c2, c3 = st.columns(3)
        population = c1.number_input("Population", 10, 500, 100, step=10)
        generations = c2.number_input("Generations", 10, 1000, 200, step=10)
        mutation = c3.number_input("Mutation Rate", 0.0, 1.0, 0.05, step=0.01)
        seed = st.number_input("Random Seed (Reproducible)", 0, 100000, 42)

    if not st.button("Optimize Delivery Route", type="primary"):
        return

    try:
        with st.spinner("Optimizing delivery route..."):
            result = controller.optimize_journey(
                start, chosen, distance_weight, time_weight,
                int(population), int(generations), float(mutation), int(seed))
    except ValueError as error:
        st.error(str(error))
        return

    if not result["success"]:
        st.error(result["message"])
        return

    st.subheader("Results")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Distance", f'{result["distance_km"]:,.2f} km')
    m2.metric("Time", f'{result["time_min"]:,.2f} min')
    m3.metric("Fitness", f'{result["fitness"]:.4f}',
              help="Fitness score of the best route found.")
    m4.metric("Time de cálculo", f'{result["execution_ms"]:,.1f} ms')

    route_chips("Visit Order", result["visit_order"])
    route_chips("Complete Route", result["full_path"])

    st.subheader("Map")
    show_graph(graph, result["full_path"])
