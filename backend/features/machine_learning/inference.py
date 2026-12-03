"""API interna de inferencia para la aplicacion Streamlit (Gustavo).

Las paginas de Streamlit deben importar estas funciones; no deben copiar
pipelines ni volver a entrenar modelos.

Ejemplo::

    from backend.features.machine_learning import inference

    features = inference.build_delivery_features(
        origin="CD", destination="C3", departure_hour=9, day_of_week=0,
        traffic_level="medium", weather="clear", package_count=2,
        package_weight_kg=4.5)
    result = inference.predict_time(features)            # Random Forest
    print(result.predicted_time_min)

Convenciones de error:
- Entrada invalida  -> ``InvalidInputError`` (subclase de ``ValueError``).
- Modelo inexistente -> ``ModelNotFoundError`` (subclase de ``FileNotFoundError``).
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from backend.features.machine_learning import config, evaluation
from backend.features.machine_learning.preprocessing import (
    VALID_RANGES,
    load_csv,
    train_test_split_by_journey,
)
from backend.features.machine_learning.schemas import (
    ClusterResult,
    InvalidInputError,
    ModelNotFoundError,
    PredictionResult,
)

SUPERVISED_MODELS = ("knn", "decision_tree", "random_forest")
UNSUPERVISED_MODELS = ("pca", "kmeans")
DEFAULT_MODEL = "random_forest"

INTEGER_FIELDS = {"hops", "departure_hour", "day_of_week", "stop_order", "package_count"}
OPTIONAL_FIELDS = {"package_weight_kg", "weather"}  # el pipeline imputa si vienen vacios


# --------------------------------------------------------------------------
# Carga de modelos
# --------------------------------------------------------------------------
def list_available_models(models_dir: Path = config.MODELS_DIR) -> list[str]:
    """Nombres de los modelos guardados (archivos ``<nombre>_pipeline.joblib``)."""
    suffix = config.MODEL_FILE_SUFFIX
    return sorted(p.name[: -len(suffix)] for p in Path(models_dir).glob(f"*{suffix}"))


@lru_cache(maxsize=8)
def _load_cached(path_str: str):
    return joblib.load(path_str)


def load_model(name: str = DEFAULT_MODEL, models_dir: Path = config.MODELS_DIR):
    """Carga un pipeline entrenado (se mantiene en cache).

    Raises:
        InvalidInputError: el nombre no pertenece a los modelos del modulo.
        ModelNotFoundError: el archivo no existe.
    """
    if name not in SUPERVISED_MODELS + UNSUPERVISED_MODELS:
        raise InvalidInputError(
            f"Modelo desconocido: {name!r}. Opciones: {SUPERVISED_MODELS + UNSUPERVISED_MODELS}")
    path = config.model_path(name, models_dir)
    if not path.exists():
        raise ModelNotFoundError(
            f"No se encontro {path}. Ejecuta: python -m backend.features.machine_learning.pipeline")
    return _load_cached(str(path.resolve()))


# --------------------------------------------------------------------------
# Validacion de entradas
# --------------------------------------------------------------------------
def _is_missing(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def validate_delivery_input(record: dict) -> dict:
    """Valida y normaliza un registro de entrega.

    Campos obligatorios: los de ``config.FEATURES`` excepto ``weather`` y
    ``package_weight_kg``, que pueden ser ``None`` (se imputan).

    Returns:
        Diccionario con tipos normalizados.

    Raises:
        InvalidInputError: con la lista completa de problemas encontrados.
    """
    if not isinstance(record, dict):
        raise InvalidInputError("La entrada debe ser un diccionario")

    errors, clean = [], {}
    for col in config.FEATURES:
        value = record.get(col)
        if _is_missing(value):
            if col in OPTIONAL_FIELDS:
                clean[col] = None if col == "weather" else np.nan
                continue
            errors.append(f"{col}: campo obligatorio")
            continue

        if col in config.CATEGORICAL_FEATURES:
            allowed = config.TRAFFIC_LEVELS if col == "traffic_level" else config.WEATHER_TYPES
            if value not in allowed:
                errors.append(f"{col}: {value!r} no esta en {allowed}")
            clean[col] = value
            continue

        if isinstance(value, bool):
            errors.append(f"{col}: no puede ser booleano")
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            errors.append(f"{col}: debe ser numerico")
            continue
        if col in INTEGER_FIELDS:
            if not number.is_integer():
                errors.append(f"{col}: debe ser entero")
                continue
            number = int(number)
        lo, hi = VALID_RANGES[col]
        if not lo <= number <= hi:
            errors.append(f"{col}: {number} fuera del rango [{lo}, {hi}]")
        clean[col] = number

    if errors:
        raise InvalidInputError("Entrada invalida: " + "; ".join(errors))
    return clean


@lru_cache(maxsize=1)
def _leg_table() -> dict:
    from backend.features.machine_learning.data_generator import build_leg_table
    from backend.utils.graph_loader import load_graph
    return build_leg_table(load_graph(config.CITY_GRAPH_PATH))


def build_delivery_features(
    origin: str,
    destination: str,
    departure_hour: int,
    day_of_week: int,
    traffic_level: str,
    weather: str | None,
    package_count: int,
    package_weight_kg: float | None,
    stop_order: int = 1,
) -> dict:
    """Arma el registro de entrada a partir de dos nodos del grafo oficial.

    ``distance_km``, ``base_time_min`` y ``hops`` se calculan con la ruta de
    menor distancia en ``city_graph.json``.

    Raises:
        InvalidInputError: nodos inexistentes, iguales, o datos invalidos.
    """
    legs = _leg_table()
    nodes = {a for a, _ in legs}
    for label, node in (("origin", origin), ("destination", destination)):
        if node not in nodes:
            raise InvalidInputError(f"{label}: nodo {node!r} no existe en el grafo")
    if origin == destination:
        raise InvalidInputError("origin y destination deben ser distintos")
    leg = legs[(origin, destination)]
    record = {
        "distance_km": leg["distance_km"],
        "base_time_min": leg["base_time_min"],
        "hops": leg["hops"],
        "departure_hour": departure_hour,
        "day_of_week": day_of_week,
        "stop_order": stop_order,
        "package_count": package_count,
        "package_weight_kg": package_weight_kg,
        "traffic_level": traffic_level,
        "weather": weather,
    }
    return validate_delivery_input(record)


# --------------------------------------------------------------------------
# Prediccion
# --------------------------------------------------------------------------
def predict_time(record: dict, model_name: str = DEFAULT_MODEL,
                 models_dir: Path = config.MODELS_DIR) -> PredictionResult:
    """Predice ``time_min`` para una entrega."""
    clean = validate_delivery_input(record)
    model = load_model(model_name, models_dir)
    X = pd.DataFrame([clean], columns=config.FEATURES)
    value = float(model.predict(X)[0])
    return PredictionResult(model=model_name, predicted_time_min=round(value, 2),
                            input_features=clean)


def predict_batch(records: list[dict], model_name: str = DEFAULT_MODEL,
                  models_dir: Path = config.MODELS_DIR) -> list[PredictionResult]:
    """Predice varias entregas. Falla completo si algun registro es invalido."""
    if not isinstance(records, list) or not records:
        raise InvalidInputError("records debe ser una lista no vacia de diccionarios")
    cleaned = []
    for i, r in enumerate(records):
        try:
            cleaned.append(validate_delivery_input(r))
        except InvalidInputError as exc:
            raise InvalidInputError(f"Registro {i}: {exc}") from exc
    model = load_model(model_name, models_dir)
    preds = model.predict(pd.DataFrame(cleaned, columns=config.FEATURES))
    return [PredictionResult(model=model_name, predicted_time_min=round(float(p), 2),
                             input_features=c) for p, c in zip(preds, cleaned)]


def predict_all_models(record: dict, models_dir: Path = config.MODELS_DIR) -> dict[str, PredictionResult]:
    """Predicciones de los tres modelos para compararlas en pantalla."""
    return {name: predict_time(record, name, models_dir) for name in SUPERVISED_MODELS}


# --------------------------------------------------------------------------
# Evaluacion y consulta de resultados
# --------------------------------------------------------------------------
def evaluate_model(model_name: str = DEFAULT_MODEL,
                   data_path: Path = config.PROCESSED_DELIVERIES_PATH,
                   models_dir: Path = config.MODELS_DIR) -> dict:
    """Recalcula MAE, RMSE y R2 del modelo guardado sobre el conjunto de prueba.

    Usa la misma particion por jornada (semilla fija) que el entrenamiento.
    """
    if model_name not in SUPERVISED_MODELS:
        raise InvalidInputError(f"Solo se evaluan modelos supervisados: {SUPERVISED_MODELS}")
    df = load_csv(data_path)
    _, X_test, _, y_test, _ = train_test_split_by_journey(df)
    model = load_model(model_name, models_dir)
    return {"model": model_name, "n_test": int(len(y_test)),
            **evaluation.regression_metrics(y_test, model.predict(X_test))}


def _read_json(path: Path) -> dict:
    if not Path(path).exists():
        raise ModelNotFoundError(f"No existe {path}. Ejecuta el entrenamiento primero.")
    return json.loads(Path(path).read_text(encoding="utf-8"))


def get_model_metrics(models_dir: Path = config.MODELS_DIR) -> dict:
    """Metadatos del ultimo entrenamiento supervisado (metricas y parametros)."""
    return _read_json(Path(models_dir) / "models_metadata.json")


def get_metrics_table(models_dir: Path = config.MODELS_DIR) -> pd.DataFrame:
    """Tabla MAE/RMSE/R2 lista para ``st.dataframe``."""
    return evaluation.metrics_table(get_model_metrics(models_dir)["results"])


def get_clustering_results(models_dir: Path = config.MODELS_DIR) -> dict:
    """Resultados de PCA y K-Means (varianza, K elegido, perfiles)."""
    return _read_json(Path(models_dir) / "unsupervised_metadata.json")


def assign_journey_cluster(journey: dict, models_dir: Path = config.MODELS_DIR) -> ClusterResult:
    """Asigna una jornada a un cluster de K-Means.

    Args:
        journey: ``total_distance_km``, ``total_time_min``, ``n_stops``,
            ``start_hour`` y ``total_packages``.
    """
    if not isinstance(journey, dict):
        raise InvalidInputError("La jornada debe ser un diccionario")
    errors, clean = [], {}
    for col in config.CLUSTER_FEATURES:
        value = journey.get(col)
        try:
            number = float(value)
            if math.isnan(number) or number < 0:
                raise ValueError
        except (TypeError, ValueError):
            errors.append(f"{col}: debe ser un numero no negativo")
            continue
        clean[col] = number
    if not errors and not 1 <= clean["n_stops"] <= config.MAX_STOPS:
        errors.append(f"n_stops: debe estar entre 1 y {config.MAX_STOPS}")
    if errors:
        raise InvalidInputError("Jornada invalida: " + "; ".join(errors))

    X = pd.DataFrame([clean], columns=config.CLUSTER_FEATURES)
    cluster = int(load_model("kmeans", models_dir).predict(X)[0])
    pcs = load_model("pca", models_dir).transform(X)[0][:2]
    profiles = {p["cluster"]: p["profile_name"]
                for p in get_clustering_results(models_dir)["kmeans"]["profiles"]}
    return ClusterResult(cluster=cluster, profile_name=profiles.get(cluster, f"Cluster {cluster}"),
                         pca_coordinates=[round(float(v), 4) for v in pcs], input_features=clean)
