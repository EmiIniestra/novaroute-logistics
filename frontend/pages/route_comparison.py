import streamlit as st

from frontend.components.result_table import show_result_table
from frontend.theme import page_header


def _best(rows, key, unit, decimals):
    """Returns 'Algorithm · value' for the row with the lowest value in `key`."""
    name, result = min(rows, key=lambda r: r[1][key])
    return f"{name} · {result[key]:,.{decimals}f} {unit}"


def render(controller):
    page_header(
        "Algorithm Comparison",
        "Runs all algorithms using the same origin, destination, and cost metric.",
    )
    ids = [n["id"] for n in controller.list_nodes()]

    with st.form("route_comparison_form"):
        col1, col2, col3 = st.columns(3)
        start = col1.selectbox("Origin", ids, index=0, key="cmp_start")
        goal = col2.selectbox("Destination", ids, index=min(8, len(ids) - 1), key="cmp_goal")
        metric = col3.selectbox("Cost Metric", controller.list_cost_metrics(), key="cmp_metric")
        submitted = st.form_submit_button("Compare", type="primary")

    if not submitted:
        st.caption("Elige un trayecto y pulsa Compare para ver cada algoritmo lado a lado.")
        return

    rows = []
    for algorithm in controller.list_algorithms():
        try:
            rows.append((algorithm, controller.search_route(algorithm, start, goal, metric)))
        except ValueError as error:
            st.warning(f"{algorithm}: {error}")

    if not rows:
        return

    if any(str(r.get("message", "")).startswith("PLACEHOLDER") for _, r in rows):
        st.warning("Some results are simulated (PLACEHOLDER) and do not represent real routes.")

    valid = [(a, r) for a, r in rows if r.get("success", True)]
    if valid:
        st.subheader("Best Result by Criterion")
        c1, c2, c3 = st.columns(3)
        c1.metric("Shortest Distance", _best(valid, "distance_km", "km", 1))
        c2.metric("Shortest Travel Time", _best(valid, "time_min", "min", 0))
        c3.metric("Fewest Explored Nodes", _best(valid, "explored_nodes", "nodes", 0))

    st.subheader("Results")
    show_result_table([{"algorithm": a, **r} for a, r in rows])
