"""Pruebas de la demostracion PySpark (requieren Java instalado)."""

import shutil

import pytest

pyspark = pytest.importorskip("pyspark")
pytestmark = pytest.mark.skipif(shutil.which("java") is None, reason="Java no disponible")

from backend.features.spark import pyspark_demo  # noqa: E402


@pytest.fixture(scope="module")
def demo(small_data_dir):
    return pyspark_demo.run_demo(path=small_data_dir["raw"]["deliveries"], save=False)


# ---------------------------- caso correcto ----------------------------
def test_reads_and_cleans(demo, small_data_dir):
    import pandas as pd
    raw = pd.read_csv(small_data_dir["raw"]["deliveries"])
    assert demo["raw_rows"] == len(raw)
    assert demo["rows_after_cleaning"] == len(raw.drop_duplicates())
    assert demo["raw_missing"]["weather"] == int(raw["weather"].isna().sum())


def test_aggregations_are_consistent_with_pandas(demo, small_data_dir):
    import pandas as pd
    raw = pd.read_csv(small_data_dir["raw"]["deliveries"]).drop_duplicates()
    expected = raw.groupby("traffic_level")["time_min"].mean().round(2)
    by_traffic = demo["dataframes"]["by_traffic"].set_index("traffic_level")
    for level, value in expected.items():
        assert by_traffic.loc[level, "avg_time_min"] == pytest.approx(value, abs=0.011)
    assert by_traffic.loc["high", "avg_time_min"] > by_traffic.loc["low", "avg_time_min"]


# ----------------------------- caso limite -----------------------------
def test_missing_weather_becomes_unknown_category(demo):
    weathers = set(demo["dataframes"]["by_weather"]["weather"])
    assert "unknown" in weathers
    assert len(demo["dataframes"]["top5_longest_journeys"]) == 5


# ----------------------------- caso de error ----------------------------
def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        pyspark_demo.run_demo(path=tmp_path / "missing.csv", save=False)
