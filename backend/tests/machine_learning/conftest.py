"""Fixtures compartidas: un dataset pequeno en una carpeta temporal.

Los entrenamientos de prueba usan 80 jornadas (no 300) para que la suite
sea rapida; las pruebas de inferencia usan los modelos oficiales guardados en
``backend/data/ml_models``.
"""

import pytest

from backend.features.machine_learning import data_generator, preprocessing


@pytest.fixture(scope="session")
def small_data_dir(tmp_path_factory):
    base = tmp_path_factory.mktemp("ml_data")
    raw = data_generator.save_raw_datasets(n_journeys=80, seed=7, raw_dir=base / "raw")
    processed = preprocessing.build_processed_datasets(
        raw["deliveries"], raw["journeys"], base / "processed")
    return {"base": base, "raw": raw, "processed": processed}
