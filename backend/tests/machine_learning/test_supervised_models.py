import math

import joblib
import numpy as np
import pandas as pd
import pytest

from backend.features.machine_learning import config, evaluation, pipeline
from backend.features.machine_learning.preprocessing import train_test_split_by_journey


@pytest.fixture(scope="module")
def trained(small_data_dir):
    base = small_data_dir["base"]
    out = pipeline.train_supervised(
        data_path=small_data_dir["processed"]["deliveries"],
        models_dir=base / "models", reports_dir=base / "reports",
        figures_dir=base / "figures", save=True)
    return out, base


# ---------------------------- caso correcto ----------------------------
def test_three_models_trained_and_saved(trained):
    out, base = trained
    for name in pipeline.SUPERVISED_MODELS:
        assert config.model_path(name, base / "models").exists()
        metrics = out["results"][name]["test"]
        assert set(metrics) == {"mae", "rmse", "r2"}
        assert all(math.isfinite(v) for v in metrics.values())
    assert (base / "models" / pipeline.METADATA_FILE).exists()
    assert (base / "figures" / "sup_metric_comparison.png").exists()


def test_models_beat_mean_baseline(trained):
    out, _ = trained
    base_rmse = out["results"]["baseline_mean"]["test"]["rmse"]
    for name in pipeline.SUPERVISED_MODELS:
        assert out["results"][name]["test"]["rmse"] < base_rmse


def test_all_models_share_target_and_features(trained):
    out, _ = trained
    assert out["target"] == "time_min"
    assert out["numeric_features"] + out["categorical_features"] == config.FEATURES


def test_saved_pipeline_reproduces_predictions(trained, small_data_dir):
    _, base = trained
    df = pd.read_csv(small_data_dir["processed"]["deliveries"])
    _, X_test, _, y_test, _ = train_test_split_by_journey(df)
    model = joblib.load(config.model_path("random_forest", base / "models"))
    pred = model.predict(X_test)
    assert len(pred) == len(y_test)
    assert np.isfinite(pred).all()


def test_knn_pipeline_contains_scaler(trained):
    _, base = trained
    knn = joblib.load(config.model_path("knn", base / "models"))
    num_pipe = knn.named_steps["preprocess"].named_transformers_["num"]
    assert "scaler" in num_pipe.named_steps


def test_tolerance_is_reported_for_each_model(trained):
    out, _ = trained
    for name in pipeline.SUPERVISED_MODELS:
        tol = out["results"][name]["test_tolerance"]
        assert 0 <= tol["within_1_min"] <= tol["within_2_min"] <= tol["within_5_min"] <= 1


# ----------------------------- caso limite -----------------------------
def test_perfect_prediction_metrics():
    m = evaluation.regression_metrics([10, 20, 30], [10, 20, 30])
    assert m == {"mae": 0.0, "rmse": 0.0, "r2": 1.0}


def test_tolerance_known_values():
    tol = evaluation.tolerance_metrics([10, 10, 10, 10], [10, 11.5, 13, 20])
    assert tol["within_1_min"] == 0.25
    assert tol["within_2_min"] == 0.5
    assert tol["within_5_min"] == 0.75
    assert tol["max_abs_error"] == 10


def test_metrics_known_values():
    m = evaluation.regression_metrics([0, 0, 0, 0], [1, -1, 1, -1])
    assert m["mae"] == pytest.approx(1.0)
    assert m["rmse"] == pytest.approx(1.0)


# ----------------------------- caso de error ----------------------------
def test_metrics_length_mismatch():
    with pytest.raises(ValueError):
        evaluation.regression_metrics([1, 2, 3], [1, 2])


def test_metrics_empty_and_nan():
    with pytest.raises(ValueError):
        evaluation.regression_metrics([], [])
    with pytest.raises(ValueError):
        evaluation.regression_metrics([1.0], [float("nan")])


def test_train_with_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        pipeline.train_supervised(data_path=tmp_path / "x.csv", save=False)
