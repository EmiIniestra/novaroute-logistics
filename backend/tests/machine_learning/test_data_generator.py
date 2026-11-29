import pandas as pd
import pytest

from backend.features.machine_learning import config, data_generator
from backend.features.machine_learning.preprocessing import VALID_RANGES, quality_report
from backend.utils.graph_loader import load_graph

CLIENTS = {f"C{i}" for i in range(1, 9)}


@pytest.fixture(scope="module")
def dataset():
    return data_generator.generate_dataset(n_journeys=60, seed=123)


# ---------------------------- caso correcto ----------------------------
def test_generation_is_reproducible():
    d1, j1 = data_generator.generate_dataset(n_journeys=20, seed=5)
    d2, j2 = data_generator.generate_dataset(n_journeys=20, seed=5)
    pd.testing.assert_frame_equal(d1, d2)
    pd.testing.assert_frame_equal(j1, j2)


def test_different_seed_changes_data():
    d1, _ = data_generator.generate_dataset(n_journeys=20, seed=5)
    d2, _ = data_generator.generate_dataset(n_journeys=20, seed=6)
    assert not d1["time_min"].equals(d2["time_min"])


def test_columns_types_and_synthetic_flag(dataset):
    deliveries, journeys = dataset
    assert list(deliveries.columns) == data_generator.DELIVERY_COLUMNS
    assert list(journeys.columns) == data_generator.JOURNEY_COLUMNS
    assert deliveries["is_synthetic"].all() and journeys["is_synthetic"].all()
    assert deliveries.isna().sum().sum() == 0
    assert pd.api.types.is_float_dtype(deliveries["time_min"])
    assert pd.api.types.is_integer_dtype(deliveries["hops"])


def test_values_within_valid_ranges(dataset):
    deliveries, _ = dataset
    for col, (lo, hi) in VALID_RANGES.items():
        assert deliveries[col].between(lo, hi).all(), col
    assert set(deliveries["traffic_level"]) <= set(config.TRAFFIC_LEVELS)
    assert set(deliveries["weather"]) <= set(config.WEATHER_TYPES)


def test_coherence_with_city_graph(dataset):
    deliveries, journeys = dataset
    assert set(deliveries["destination_node"]) <= CLIENTS
    first = deliveries[deliveries["stop_order"] == 1]
    assert (first["origin_node"] == "CD").all()
    # CD -> C8 tiene conexion directa de 4.6 km y 8 min en city_graph.json
    cd_c8 = deliveries[(deliveries["origin_node"] == "CD") & (deliveries["destination_node"] == "C8")]
    if not cd_c8.empty:
        assert (cd_c8["distance_km"] == 4.6).all() and (cd_c8["base_time_min"] == 8.0).all()
    assert journeys["route"].str.startswith("CD-").all()
    assert journeys["route"].str.endswith("-CD").all()
    assert journeys["n_stops"].between(config.MIN_STOPS, config.MAX_STOPS).all()


def test_journey_totals_match_deliveries(dataset):
    deliveries, journeys = dataset
    agg = deliveries.groupby("journey_id").agg(n=("delivery_id", "count"),
                                               t=("time_min", "sum"),
                                               p=("package_count", "sum"))
    merged = journeys.set_index("journey_id").join(agg)
    assert (merged["n"] == merged["n_stops"]).all()
    assert (merged["p"] == merged["total_packages"]).all()
    assert (merged["t"] - merged["delivery_time_min"]).abs().max() < 0.05
    # Cada cliente se visita una sola vez por jornada
    assert not deliveries.duplicated(["journey_id", "destination_node"]).any()


def test_observed_time_exceeds_nominal_time(dataset):
    deliveries, _ = dataset
    # tiempo observado = nominal * factores >= 1 + servicio (>= 3.5 min) +/- ruido
    assert (deliveries["time_min"] > deliveries["base_time_min"]).mean() > 0.99


def test_shortest_paths_are_symmetric():
    legs = data_generator.build_leg_table(load_graph(config.CITY_GRAPH_PATH))
    assert len(legs) == 15 * 15
    for (a, b), leg in legs.items():
        assert leg["distance_km"] == legs[(b, a)]["distance_km"]


# ----------------------------- caso limite -----------------------------
def test_single_journey():
    deliveries, journeys = data_generator.generate_dataset(n_journeys=1, seed=1)
    assert len(journeys) == 1
    assert len(deliveries) == journeys.loc[0, "n_stops"]


def test_quality_issue_injection_counts(dataset):
    deliveries, _ = dataset
    raw = data_generator.inject_quality_issues(deliveries, seed=1)
    report = quality_report(raw)
    assert report["duplicated_rows"] == config.N_DUPLICATED_ROWS
    assert report["missing_by_column"]["weather"] >= 1
    assert len(raw) == len(deliveries) + config.N_DUPLICATED_ROWS


# ----------------------------- caso de error ----------------------------
@pytest.mark.parametrize("bad", [0, -3, 2.5, "10"])
def test_invalid_number_of_journeys(bad):
    with pytest.raises(ValueError):
        data_generator.generate_dataset(n_journeys=bad)
