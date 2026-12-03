import numpy as np
import pandas as pd
import pytest

from backend.features.machine_learning import config, preprocessing


@pytest.fixture()
def raw(small_data_dir):
    return pd.read_csv(small_data_dir["raw"]["deliveries"])


# ---------------------------- caso correcto ----------------------------
def test_quality_report_detects_injected_defects(raw):
    report = preprocessing.quality_report(raw)
    assert report["duplicated_rows"] == config.N_DUPLICATED_ROWS
    assert set(report["missing_by_column"]) == {"weather", "package_weight_kg"}
    assert sum(report["out_of_range"].values()) == 0
    assert report["non_synthetic_rows"] == 0


def test_clean_removes_duplicates_but_keeps_missing_for_pipeline(raw):
    clean = preprocessing.clean_deliveries(raw)
    assert clean["delivery_id"].is_unique
    assert len(clean) == len(raw) - config.N_DUPLICATED_ROWS
    # Los faltantes se conservan: se imputan dentro del Pipeline (sin fuga).
    assert clean["weather"].isna().sum() > 0


def test_split_by_journey_has_no_overlap(small_data_dir):
    df = pd.read_csv(small_data_dir["processed"]["deliveries"])
    X_tr, X_te, y_tr, y_te, groups = preprocessing.train_test_split_by_journey(df)
    test_journeys = set(df.loc[X_te.index, "journey_id"])
    assert test_journeys.isdisjoint(set(groups))
    assert len(X_tr) + len(X_te) == len(df)
    assert list(X_tr.columns) == config.FEATURES


def test_preprocessor_imputes_and_scales(raw):
    clean = preprocessing.clean_deliveries(raw)
    X, _ = preprocessing.split_features_target(clean)
    out = preprocessing.build_preprocessor(scale_numeric=True).fit_transform(X)
    assert not np.isnan(out).any()
    n_num = len(config.NUMERIC_FEATURES)
    assert np.allclose(out[:, :n_num].mean(axis=0), 0, atol=1e-8)


# ----------------------------- caso limite -----------------------------
def test_out_of_range_and_invalid_categories_are_removed(raw):
    bad = raw.drop_duplicates().copy()
    bad.loc[bad.index[0], "time_min"] = -5           # fuera de rango
    bad.loc[bad.index[1], "traffic_level"] = "jam"   # categoria invalida
    bad.loc[bad.index[2], "departure_hour"] = 23     # limite superior valido
    clean = preprocessing.clean_deliveries(bad)
    assert len(clean) == len(bad) - 2
    assert 23 in clean["departure_hour"].values


def test_tree_preprocessor_does_not_scale(raw):
    pre = preprocessing.build_preprocessor(scale_numeric=False)
    assert "scaler" not in pre.transformers[0][1].named_steps


# ----------------------------- caso de error ----------------------------
def test_missing_required_column_raises(raw):
    with pytest.raises(ValueError, match="Faltan columnas"):
        preprocessing.clean_deliveries(raw.drop(columns=["time_min"]))
    with pytest.raises(ValueError):
        preprocessing.quality_report(raw.drop(columns=["weather"]))


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        preprocessing.load_csv(tmp_path / "no_existe.csv")
