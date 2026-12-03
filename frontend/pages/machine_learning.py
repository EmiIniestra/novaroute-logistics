
import json

import pandas as pd
import plotly.express as px
import streamlit as st

from frontend.services import ml_service
from frontend.theme import (
    INK,
    LINE,
    MUTED,
    SIGNAL,
    SURFACE,
    TEXT,
    page_header,
)

DAYS = [
    "Monday", "Tuesday", "Wednesday", "Thursday",
    "Friday", "Saturday", "Sunday",
]

PROFILE_NAMES = {
    "Jornadas largas": "Long Journeys",
    "Jornadas cortas": "Short Journeys",
}

FONT = "Schibsted Grotesk, Segoe UI, sans-serif"


def _chart_layout(fig, height=350):
    fig.update_layout(
        height=height,
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(family=FONT, color=TEXT),
        margin=dict(l=15, r=15, t=35, b=15),
        legend_title_text="",
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor=LINE)
    return fig


def _render_clustering_dashboard(data):
    """Render the K-Means and PCA analysis dashboard."""

    if not isinstance(data, dict):
        st.warning("Clustering results are not available in the expected format.")
        return

    pca = data.get("pca", {})
    kmeans = data.get("kmeans", {})
    profiles = kmeans.get("profiles", [])
    evaluations = kmeans.get("k_evaluation", [])

    n_journeys = data.get("n_journeys", 0)
    chosen_k = kmeans.get("chosen_k", len(profiles))
    silhouette = kmeans.get("silhouette", 0)

    st.subheader("Clustering Overview")
    st.caption(
        "Unsupervised learning analysis using K-Means "
        "and Principal Component Analysis."
    )

    # Main metrics
    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Journeys Analyzed", f"{n_journeys:,}")
    c2.metric("Clusters Identified", chosen_k)
    c3.metric("Silhouette Score", f"{silhouette:.3f}")
    c4.metric(
        "Components for 80% Variance",
        pca.get("components_for_80pct", "N/A"),
    )

    st.divider()

    # Cluster distribution
    st.subheader("Cluster Distribution")

    if profiles:
        distribution = pd.DataFrame(profiles)

        if "n_journeys" in distribution.columns:
            distribution["Profile"] = distribution["profile_name"].replace(
                PROFILE_NAMES
            )

            fig = px.bar(
                distribution,
                x="Profile",
                y="n_journeys",
                color="Profile",
                text="n_journeys",
                color_discrete_sequence=[INK, SIGNAL],
                labels={
                    "Profile": "Journey Profile",
                    "n_journeys": "Number of Journeys",
                },
            )

            fig.update_traces(
                textposition="outside",
                showlegend=False,
            )

            st.plotly_chart(
                _chart_layout(fig, 300),
                use_container_width=True,
            )

    st.divider()

    # PCA explained variance
    st.subheader("Principal Component Analysis (PCA)")

    variance = pca.get("explained_variance_ratio", [])
    cumulative = pca.get("cumulative_variance", [])

    if variance:
        components = [f"PC{i + 1}" for i in range(len(variance))]

        variance_df = pd.DataFrame({
            "Component": components,
            "Explained Variance (%)": [v * 100 for v in variance],
            "Cumulative Variance (%)": [v * 100 for v in cumulative],
        })

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Explained Variance**")

            fig = px.bar(
                variance_df,
                x="Component",
                y="Explained Variance (%)",
                text_auto=".1f",
                color_discrete_sequence=[INK],
            )

            st.plotly_chart(
                _chart_layout(fig, 320),
                use_container_width=True,
            )

        with col2:
            st.markdown("**Cumulative Explained Variance**")

            fig = px.line(
                variance_df,
                x="Component",
                y="Cumulative Variance (%)",
                markers=True,
                text=variance_df["Cumulative Variance (%)"].map(
                    lambda x: f"{x:.1f}%"
                ),
            )

            fig.update_traces(
                line=dict(color=SIGNAL, width=3),
                marker=dict(size=9),
                textposition="top center",
            )

            fig.add_hline(
                y=80,
                line_dash="dash",
                line_color=MUTED,
                annotation_text="80% Threshold",
            )

            fig.update_yaxes(range=[0, 105])

            st.plotly_chart(
                _chart_layout(fig, 320),
                use_container_width=True,
            )

        st.dataframe(
            variance_df.style.format({
                "Explained Variance (%)": "{:.2f}%",
                "Cumulative Variance (%)": "{:.2f}%",
            }),
            use_container_width=True,
            hide_index=True,
        )

    st.divider()

    # K-Means evaluation
    st.subheader("K-Means Model Evaluation")

    if evaluations:
        evaluation_df = pd.DataFrame(evaluations)

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Silhouette Score by K**")

            fig = px.line(
                evaluation_df,
                x="k",
                y="silhouette",
                markers=True,
                labels={
                    "k": "Number of Clusters (K)",
                    "silhouette": "Silhouette Score",
                },
            )

            fig.add_vline(
                x=chosen_k,
                line_dash="dash",
                line_color=SIGNAL,
                annotation_text=f"Selected K = {chosen_k}",
            )

            fig.update_traces(
                line=dict(color=INK, width=3),
                marker=dict(size=9),
            )

            st.plotly_chart(
                _chart_layout(fig, 320),
                use_container_width=True,
            )

        with col2:
            st.markdown("**Inertia by K**")

            fig = px.line(
                evaluation_df,
                x="k",
                y="inertia",
                markers=True,
                labels={
                    "k": "Number of Clusters (K)",
                    "inertia": "Inertia",
                },
            )

            fig.update_traces(
                line=dict(color=SIGNAL, width=3),
                marker=dict(size=9),
            )

            st.plotly_chart(
                _chart_layout(fig, 320),
                use_container_width=True,
            )

        st.caption(
            f"Selected K = {chosen_k}. "
            "The model selects the number of clusters "
            "according to the silhouette score."
        )

    st.divider()

    # Cluster profiles
    st.subheader("Cluster Profiles")

    if profiles:
        profile_df = pd.DataFrame(profiles)

        if "profile_name" in profile_df.columns:
            profile_df["profile_name"] = profile_df[
                "profile_name"
            ].replace(PROFILE_NAMES)

        display_labels = {
            "cluster": "Cluster",
            "profile_name": "Profile",
            "n_journeys": "Journeys",
            "total_distance_km": "Total Distance (km)",
            "total_time_min": "Total Time (min)",
            "n_stops": "Number of Stops",
            "start_hour": "Start Hour",
            "total_packages": "Total Packages",
        }

        profile_df = profile_df.rename(columns=display_labels)

        st.dataframe(
            profile_df.style.format({
                "Total Distance (km)": "{:.2f}",
                "Total Time (min)": "{:.2f}",
                "Number of Stops": "{:.2f}",
                "Start Hour": "{:.2f}",
                "Total Packages": "{:.2f}",
            }, na_rep="N/A"),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("**Individual Cluster Summaries**")

        columns = st.columns(len(profiles))

        for column, profile in zip(columns, profiles):
            profile_name = PROFILE_NAMES.get(
                profile.get("profile_name"),
                profile.get("profile_name", "Cluster"),
            )

            with column:
                st.markdown(f"**{profile_name}**")

                st.metric(
                    "Journeys",
                    f'{profile.get("n_journeys", 0):,}',
                )

                st.metric(
                    "Average Distance",
                    f'{profile.get("total_distance_km", 0):.2f} km',
                )

                st.metric(
                    "Average Duration",
                    f'{profile.get("total_time_min", 0):.2f} min',
                )

                st.metric(
                    "Average Stops",
                    f'{profile.get("n_stops", 0):.2f}',
                )

                st.metric(
                    "Average Packages",
                    f'{profile.get("total_packages", 0):.2f}',
                )

    # PCA feature loadings
    loadings = pca.get("loadings", {})

    if loadings:
        with st.expander("Explore PCA Component Loadings"):
            loading_df = pd.DataFrame(loadings).T
            loading_df.index.name = "Component"
            loading_df.index = loading_df.index.astype(str)

            st.dataframe(
                loading_df.style.format("{:.4f}"),
                use_container_width=True,
            )


def render(controller):
    page_header(
        "Machine Learning: Travel Time Prediction",
        "Uses pre-trained models. No models are retrained in this section.",
    )

    if not ml_service.is_available():
        st.error(
            f"Machine learning module unavailable: {ml_service.get_error()}"
        )
        return

    ids = [n["id"] for n in controller.list_nodes()]

    tab1, tab2, tab3 = st.tabs([
        "Prediction",
        "Metrics",
        "Clustering",
    ])

    # -------------------------------------------------
    # PREDICTION
    # -------------------------------------------------

    with tab1:
        if not ids:
            st.warning("No network nodes are available.")
        else:
            try:
                models = ml_service.list_models()
            except Exception as error:
                st.error(str(error))
                models = []

            supervised = [
                model for model in models
                if model in ("knn", "decision_tree", "random_forest")
            ]

            if not supervised:
                st.warning("No supervised models are available.")
            else:
                st.subheader("Route Configuration")

                with st.form("ml_predict_form"):
                    st.markdown("**Route**")

                    c1, c2 = st.columns(2)

                    origin = c1.selectbox(
                        "Origin",
                        ids,
                        index=0,
                        key="ml_o",
                    )

                    destination = c2.selectbox(
                        "Destination",
                        ids,
                        index=min(8, len(ids) - 1),
                        key="ml_d",
                    )

                    st.markdown("**Travel Conditions**")

                    c3, c4 = st.columns(2)

                    hour = c3.slider(
                        "Departure Time",
                        0,
                        23,
                        9,
                        format="%d:00",
                    )

                    day = c4.selectbox(
                        "Day of the Week",
                        list(range(7)),
                        format_func=lambda d: DAYS[d],
                    )

                    c5, c6 = st.columns(2)

                    traffic = c5.selectbox(
                        "Traffic",
                        ml_service.traffic_levels(),
                    )

                    weather = c6.selectbox(
                        "Weather",
                        ml_service.weather_types(),
                    )

                    st.markdown("**Load and Model**")

                    c7, c8, c9 = st.columns(3)

                    count = c7.number_input(
                        "Number of Packages",
                        1,
                        50,
                        2,
                    )

                    weight = c8.number_input(
                        "Total Weight (kg)",
                        0.1,
                        500.0,
                        4.5,
                    )

                    model_name = c9.selectbox(
                        "Prediction Model",
                        supervised,
                    )

                    submitted = st.form_submit_button(
                        "Predict Travel Time",
                        type="primary",
                    )

                if submitted:
                    try:
                        features, result = ml_service.predict_time(
                            origin,
                            destination,
                            hour,
                            day,
                            traffic,
                            weather,
                            int(count),
                            float(weight),
                            model_name,
                        )

                        st.subheader("Prediction Result")

                        st.metric(
                            "Estimated Travel Time",
                            f'{result["predicted_time_min"]:.2f} min',
                        )

                        st.caption(
                            f'Model Used: {result["model"]}'
                        )

                        st.subheader("Model Comparison")

                        st.dataframe(
                            ml_service.predict_all(features),
                            use_container_width=True,
                            hide_index=True,
                        )

                    except (ValueError, FileNotFoundError) as error:
                        st.error(str(error))

    # -------------------------------------------------
    # METRICS
    # -------------------------------------------------

    with tab2:
        st.subheader("Model Performance Metrics")

        try:
            metrics = ml_service.metrics_table()

            if metrics is None or (
                isinstance(metrics, pd.DataFrame) and metrics.empty
            ):
                st.info("No model metrics are available.")
            else:
                st.dataframe(
                    metrics,
                    use_container_width=True,
                    hide_index=True,
                )

        except Exception as error:
            st.error(str(error))

    # -------------------------------------------------
    # CLUSTERING
    # -------------------------------------------------

    with tab3:
        try:
            clustering_data = ml_service.clustering_results()
            _render_clustering_dashboard(clustering_data)

        except Exception as error:
            st.error(f"Unable to load clustering results: {error}")

        st.divider()

        st.subheader("Assign a Profile to a Journey")

        st.caption(
            "Enter a journey in JSON format using the features "
            "required by the machine learning module."
        )

        text = st.text_area(
            "Journey Data (JSON)",
            value="{}",
            height=150,
        )

        if st.button("Assign Cluster", type="primary"):
            try:
                journey = json.loads(text)

                if not isinstance(journey, dict):
                    raise ValueError(
                        "Journey data must be a JSON object."
                    )

                result = ml_service.assign_cluster(journey)

                st.success(
                    f'Assigned Profile: {PROFILE_NAMES.get(result["profile_name"], result["profile_name"])}'
                )

                coordinates = result.get("pca_coordinates")

                if coordinates is not None:
                    st.markdown("**PCA Coordinates**")
                    st.write(coordinates)

            except json.JSONDecodeError:
                st.error("Invalid JSON. Please check your input.")

            except (ValueError, FileNotFoundError) as error:
                st.error(str(error))
