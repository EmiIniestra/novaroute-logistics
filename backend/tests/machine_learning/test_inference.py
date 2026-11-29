"""Pruebas de la API para Streamlit usando los modelos oficiales guardados."""

import json

import pytest

from backend.features.machine_learning import config, inference
from backend.features.machine_learning.schemas import (
    ClusterResult, InvalidInputError, ModelNotFoundError, PredictionResult,
)

pytestmark = pytest.mark.skipif(
    not (config.MODELS_DIR / "random_forest.joblib").exists(),
    reason="Modelos no generados: ejecutar backend.features.machine_learning.pipeline")


@pytest.fixture()
def record():
    return inference.build_delivery_features(
        origin="CD", destination="C3", departure_hour=9, day_of_week=0,
        traffic_level="medium", weather="clear", package_count=2, package_weight_kg=4.5)


# ---------------------------- caso correcto ----------------------------
def test_build_features_uses_city_graph(record):
    # Ruta de menor distancia CD-C3 en city_graph.json: 14.5 km, 27 min, 4 conexiones
    assert record["distance_km"] == 14.5
    assert record["base_time_min"] == 27.0
    assert record["hops"] == 4


def test_predict_time_returns_prediction_result(record):
    result = inference.predict_time(record)
    assert isinstance(result, PredictionResult)
    assert result.model == "random_forest"
    assert result.success is True
    # Valor esperado por la regla de simulacion: 27*1.25 + 2 + 1.5*2 + 0.45 = 39.2
    assert 30 < result.predicted_time_min < 50
    assert set(result.to_dict()) == {"model", "predicted_time_min", "input_features",
                                     "success", "message"}


def test_predict_all_models(record):
    results = inference.predict_all_models(record)
    assert set(results) == set(inference.SUPERVISED_MODELS)


def test_predict_batch(record):
    other = dict(record, traffic_level="high")
    out = inference.predict_batch([record, other], "decision_tree")
    assert len(out) == 2
    assert out[1].predicted_time_min > out[0].predicted_time_min


def test_evaluate_model_matches_saved_metadata():
    live = inference.evaluate_model("random_forest")
    saved = inference.get_model_metrics()["results"]["random_forest"]["test"]
    for key in ("mae", "rmse", "r2"):
        assert live[key] == pytest.approx(saved[key], rel=1e-9)


def test_metrics_table_and_clustering_results():
    table = inference.get_metrics_table()
    assert {"knn", "decision_tree", "random_forest"} <= set(table["model"])
    clusters = inference.get_clustering_results()
    assert clusters["kmeans"]["chosen_k"] >= 2
    json.dumps(inference.get_model_metrics())  # serializable para MongoDB


def test_assign_journey_cluster():
    res = inference.assign_journey_cluster({"total_distance_km": 90, "total_time_min": 230,
                                            "n_stops": 7, "start_hour": 9, "total_packages": 13})
    assert isinstance(res, ClusterResult)
    assert len(res.pca_coordinates) == 2


# ----------------------------- caso limite -----------------------------
def test_optional_fields_are_imputed(record):
    result = inference.predict_time(dict(record, weather=None, package_weight_kg=None))
    assert result.predicted_time_min > 0


def test_boundary_values_are_accepted(record):
    edge = dict(record, departure_hour=23, package_count=5, day_of_week=5, stop_order=8)
    assert inference.predict_time(edge, "knn").success


def test_numeric_strings_are_normalized(record):
    clean = inference.validate_delivery_input(dict(record, package_count="3"))
    assert clean["package_count"] == 3


# ----------------------------- caso de error ----------------------------
@pytest.mark.parametrize("change, message", [
    ({"traffic_level": "jam"}, "traffic_level"),
    ({"departure_hour": 3}, "departure_hour"),
    ({"package_count": 1.5}, "entero"),
    ({"distance_km": "lejos"}, "numerico"),
    ({"hops": True}, "booleano"),
])
def test_invalid_values(record, change, message):
    with pytest.raises(InvalidInputError, match=message):
        inference.predict_time(dict(record, **change))


def test_missing_required_field(record):
    bad = dict(record)
    del bad["distance_km"]
    with pytest.raises(InvalidInputError, match="obligatorio"):
        inference.predict_time(bad)


def test_unknown_model_and_missing_file(record, tmp_path):
    with pytest.raises(InvalidInputError):
        inference.predict_time(record, "svm")
    with pytest.raises(ModelNotFoundError):
        inference.predict_time(record, "knn", models_dir=tmp_path)


@pytest.mark.parametrize("origin, destination", [("CD", "C99"), ("C1", "C1")])
def test_invalid_nodes(origin, destination):
    with pytest.raises(InvalidInputError):
        inference.build_delivery_features(origin, destination, 9, 0, "low", "clear", 1, 2.0)


def test_invalid_inputs_types():
    with pytest.raises(InvalidInputError):
        inference.predict_time(["no", "es", "dict"])
    with pytest.raises(InvalidInputError):
        inference.predict_batch([])
    with pytest.raises(InvalidInputError):
        inference.assign_journey_cluster({"total_distance_km": -1})
