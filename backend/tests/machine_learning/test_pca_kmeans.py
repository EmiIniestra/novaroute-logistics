import numpy as np
import pandas as pd
import pytest

from backend.features.machine_learning import config, kmeans, pipeline, preprocessing


@pytest.fixture(scope="module")
def result(small_data_dir):
    base = small_data_dir["base"]
    return pipeline.run_unsupervised(
        data_path=small_data_dir["processed"]["journeys"], models_dir=base / "models_u",
        reports_dir=base / "reports_u", figures_dir=base / "figures_u", save=True), base


# ---------------------------- caso correcto ----------------------------
def test_pca_explained_variance(result):
    res, _ = result
    ratio = np.array(res["pca"]["explained_variance_ratio"])
    assert len(ratio) == len(config.CLUSTER_FEATURES)
    assert ratio.sum() == pytest.approx(1.0)
    assert (np.diff(ratio) <= 1e-12).all()          # ordenadas de mayor a menor
    assert 1 <= res["pca"]["components_for_80pct"] <= len(ratio)


def test_kmeans_choice_and_profiles(result):
    res, base = result
    k = res["kmeans"]["chosen_k"]
    assert 2 <= k <= 6
    profiles = res["profiles_table"]
    assert len(profiles) == k
    assert profiles["n_journeys"].sum() == res["n_journeys"]
    assert profiles["profile_name"].is_unique
    assert config.model_path("kmeans", base / "models_u").exists()
    assert config.model_path("pca", base / "models_u").exists()
    assert (base / "figures_u" / "kmeans_elbow_silhouette.png").exists()


def test_inertia_decreases_with_k(result):
    res, _ = result
    inertia = res["k_table"]["inertia"].to_numpy()
    assert (np.diff(inertia) < 0).all()


# ----------------------------- caso limite -----------------------------
def test_choose_k_respects_max():
    table = pd.DataFrame({"k": [2, 3, 7], "inertia": [3, 2, 1], "silhouette": [0.2, 0.3, 0.9]})
    assert kmeans.choose_k(table, max_k=6) == 3


# ----------------------------- caso de error ----------------------------
def test_missing_cluster_column(small_data_dir):
    journeys = pd.read_csv(small_data_dir["processed"]["journeys"])
    with pytest.raises(ValueError):
        preprocessing.journey_matrix(journeys.drop(columns=["n_stops"]))


def test_too_few_journeys(small_data_dir):
    journeys = pd.read_csv(small_data_dir["processed"]["journeys"]).head(5)
    with pytest.raises(ValueError):
        preprocessing.journey_matrix(journeys)


@pytest.mark.parametrize("k", [1, 0, 2.5])
def test_invalid_k(small_data_dir, k):
    X = preprocessing.journey_matrix(pd.read_csv(small_data_dir["processed"]["journeys"]))
    with pytest.raises(ValueError):
        kmeans.fit_kmeans(X, k)
