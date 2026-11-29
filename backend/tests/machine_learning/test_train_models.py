import math

import joblib
import numpy as np
import pandas as pd
import pytest

from backend.features.machine_learning import config, evaluation, train_models
from backend.features.machine_learning.preprocessing import train_test_split_by_journey


@pytest.fixture(scope="module")
def trained(small_data_dir):
    base = small_data_dir["base"]
    out = train_models.train_all(
        data_path=small_data_dir["processed"]["deliveries"],
        models_dir=base / "models", reports_dir=base / "reports",
        figures_dir=base / "figures", save=True)
    return out, base


# ---------------------------- caso correcto ----------------------------
def test_three_models_trained_and_saved(trained):
    out, base = trained
    for name in train_models.SUPERVISED_MODELS:
        assert (base / "models" / f"{name}.joblib").exists()
        metrics = out["results"][name]["test"]
        assert set(metrics) == {"mae", "rmse", "r2"}
        assert all(math.isfinite(v) for v in metrics.values())
    assert (base / "models" / train_models.METADATA_FILE).exists()
    assert (base / "figures" / "sup_metric_comparison.png").exists()


def test_models_beat_mean_baseline(trained):
    out, _ = trained
    base_rmse = out["results"]["baseline_mean"]["test"]["rmse"]
    for name in train_models.SUPERVISED_MODELS:
        assert out["results"][name]["test"]["rmse"] < base_rmse


def test_all_models_share_target_and_features(trained):
    out, _ = trained
    assert out["target"] == "time_min"
    assert out["numeric_features"] + out["categorical_features"] == config.FEATURES


def test_saved_pipeline_reproduces_predictions(trained, small_data_dir):
    _, base = trained
    df = pd.read_csv(small_data_dir["processed"]["deliveries"])
    _, X_test, _, y_test, _ = train_test_split_by_journey(df)
    model = joblib.load(base / "models" / "random_forest.joblib")
    pred = model.predict(X_test)
    assert len(pred) == len(y_test)
    assert np.isfinite(pred).all()


def test_knn_pipeline_contains_scaler(trained):
    _, base = trained
    knn = joblib.load(base / "models" / "knn.joblib")
    num_pipe = knn.named_steps["preprocess"].named_transformers_["num"]
    assert "scaler" in num_pipe.named_steps


# ----------------------------- caso limite -----------------------------
def test_perfect_prediction_metrics():
    m = evaluation.regression_metrics([10, 20, 30], [10, 20, 30])
    assert m == {"mae": 0.0, "rmse": 0.0, "r2": 1.0}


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
        train_models.train_all(data_path=tmp_path / "x.csv", save=False)
