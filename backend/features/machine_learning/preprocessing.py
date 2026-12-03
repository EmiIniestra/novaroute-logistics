"""Validacion, limpieza y preprocesamiento de los datos de NovaRoute.

Decision importante para evitar fuga de informacion (*data leakage*):
la limpieza que se guarda en ``*_processed.csv`` solo aplica reglas
deterministas (duplicados, tipos y rangos). La imputacion de faltantes, el
escalado y la codificacion one-hot se hacen DENTRO del ``Pipeline`` de
scikit-learn, de modo que sus parametros se aprenden unicamente con el
conjunto de entrenamiento.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from backend.features.machine_learning import config

REQUIRED_DELIVERY_COLUMNS = [
    "delivery_id", "journey_id", "journey_date", "day_of_week", "stop_order",
    "origin_node", "destination_node", "distance_km", "base_time_min", "hops",
    "departure_hour", "traffic_level", "weather", "package_count",
    "package_weight_kg", "time_min", "is_synthetic",
]

# Rangos validos (limites inclusivos) acordados con el escenario del proyecto.
VALID_RANGES = {
    "day_of_week": (0, 5),          # lunes (0) a sabado (5)
    "stop_order": (1, config.MAX_STOPS),
    "distance_km": (0.1, 60.0),
    "base_time_min": (1.0, 120.0),
    "hops": (1, 14),
    "departure_hour": (6, 23),
    "package_count": (1, 5),
    "package_weight_kg": (0.0, 60.0),
    "time_min": (1.0, 300.0),
}
VALID_CATEGORIES = {
    "traffic_level": set(config.TRAFFIC_LEVELS),
    "weather": set(config.WEATHER_TYPES),
}


def load_csv(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No existe el archivo de datos: {path}")
    return pd.read_csv(path)


def missing_columns(df: pd.DataFrame, required: list[str] = REQUIRED_DELIVERY_COLUMNS) -> list[str]:
    return [c for c in required if c not in df.columns]


def quality_report(df: pd.DataFrame) -> dict:
    """Resume la calidad del dataset de entregas sin modificarlo."""
    absent = missing_columns(df)
    if absent:
        raise ValueError(f"Faltan columnas obligatorias: {absent}")

    out_of_range = {}
    for col, (lo, hi) in VALID_RANGES.items():
        values = df[col].dropna()
        out_of_range[col] = int(((values < lo) | (values > hi)).sum())

    invalid_categories = {}
    for col, allowed in VALID_CATEGORIES.items():
        values = df[col].dropna()
        invalid_categories[col] = int((~values.isin(allowed)).sum())

    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "missing_by_column": {k: int(v) for k, v in df.isna().sum().items() if v > 0},
        "duplicated_rows": int(df.duplicated().sum()),
        "duplicated_delivery_ids": int(df["delivery_id"].duplicated().sum()),
        "out_of_range": out_of_range,
        "invalid_categories": invalid_categories,
        "non_synthetic_rows": int((~df["is_synthetic"].astype(bool)).sum()),
    }


def clean_deliveries(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica la limpieza determinista y devuelve una copia.

    1. Elimina duplicados exactos y ``delivery_id`` repetidos.
    2. Convierte tipos.
    3. Elimina filas con valores fuera de rango o categorias invalidas.
    4. Conserva los faltantes de ``weather`` y ``package_weight_kg``: se
       imputan dentro del pipeline para no filtrar informacion del conjunto
       de prueba.
    """
    absent = missing_columns(df)
    if absent:
        raise ValueError(f"Faltan columnas obligatorias: {absent}")

    clean = df.drop_duplicates().drop_duplicates(subset="delivery_id").copy()

    int_cols = ["day_of_week", "stop_order", "hops", "departure_hour", "package_count"]
    float_cols = ["distance_km", "base_time_min", "package_weight_kg", "time_min"]
    for col in int_cols:
        clean[col] = pd.to_numeric(clean[col], errors="coerce")
    for col in float_cols:
        clean[col] = pd.to_numeric(clean[col], errors="coerce").astype(float)

    # Filas sin objetivo o sin variables estructurales no se pueden usar.
    structural = ["distance_km", "base_time_min", "hops", "departure_hour",
                  "day_of_week", "stop_order", "package_count", "traffic_level", "time_min"]
    clean = clean.dropna(subset=structural)
    for col in int_cols:
        clean[col] = clean[col].astype(int)

    mask = pd.Series(True, index=clean.index)
    for col, (lo, hi) in VALID_RANGES.items():
        values = clean[col]
        mask &= values.isna() | values.between(lo, hi)
    for col, allowed in VALID_CATEGORIES.items():
        mask &= clean[col].isna() | clean[col].isin(allowed)

    clean = clean[mask]
    clean["is_synthetic"] = clean["is_synthetic"].astype(bool)
    return clean.sort_values("delivery_id").reset_index(drop=True)


def build_processed_datasets(
    raw_deliveries_path: Path = config.RAW_DELIVERIES_PATH,
    raw_journeys_path: Path = config.RAW_JOURNEYS_PATH,
    processed_dir: Path = config.PROCESSED_DIR,
) -> dict[str, Path]:
    """Lee los CSV crudos, limpia y escribe los CSV procesados."""
    deliveries = clean_deliveries(load_csv(raw_deliveries_path))
    journeys = load_csv(raw_journeys_path).drop_duplicates(subset="journey_id")
    # Solo se conservan jornadas con entregas validas.
    journeys = journeys[journeys["journey_id"].isin(deliveries["journey_id"])]

    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    d_path = processed_dir / config.PROCESSED_DELIVERIES_PATH.name
    j_path = processed_dir / config.PROCESSED_JOURNEYS_PATH.name
    deliveries.to_csv(d_path, index=False)
    journeys.to_csv(j_path, index=False)
    return {"deliveries": d_path, "journeys": j_path}


def build_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    """Crea el transformador de columnas usado por todos los modelos.

    Args:
        scale_numeric: ``True`` para KNN (sensible a la escala); los arboles no
            lo necesitan, pero se conserva la imputacion.
    """
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    categorical_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
    return ColumnTransformer([
        ("num", Pipeline(numeric_steps), config.NUMERIC_FEATURES),
        ("cat", Pipeline(categorical_steps), config.CATEGORICAL_FEATURES),
    ])


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    absent = [c for c in config.FEATURES + [config.TARGET] if c not in df.columns]
    if absent:
        raise ValueError(f"Faltan columnas para el modelo: {absent}")
    return df[config.FEATURES].copy(), df[config.TARGET].astype(float)


def journey_matrix(journeys: pd.DataFrame) -> pd.DataFrame:
    """Variables de jornada para PCA y K-Means (``config.CLUSTER_FEATURES``).

    Raises:
        ValueError: faltan columnas, hay faltantes o hay menos jornadas que K evaluados.
    """
    absent = [c for c in config.CLUSTER_FEATURES if c not in journeys.columns]
    if absent:
        raise ValueError(f"Faltan columnas para clustering: {absent}")
    X = journeys[config.CLUSTER_FEATURES].astype(float)
    if X.isna().any().any():
        raise ValueError("Las variables de clustering no deben contener faltantes")
    if len(X) < config.MAX_K_EVALUATED + 1:
        raise ValueError("Se requieren mas jornadas que el maximo de clusters evaluado")
    return X


def train_test_split_by_journey(
    df: pd.DataFrame,
    test_size: float = config.TEST_SIZE,
    seed: int = config.RANDOM_SEED,
):
    """Separa entrenamiento y prueba por *jornada* completa.

    Las entregas de una misma jornada comparten clima y fecha; si se
    repartieran entre ambos conjuntos, el modelo veria informacion de la
    prueba durante el entrenamiento. Por ello se separan jornadas enteras.
    """
    journeys = np.sort(df["journey_id"].unique())
    train_j, test_j = train_test_split(journeys, test_size=test_size, random_state=seed)
    train_df = df[df["journey_id"].isin(train_j)]
    test_df = df[df["journey_id"].isin(test_j)]
    X_train, y_train = split_features_target(train_df)
    X_test, y_test = split_features_target(test_df)
    return X_train, X_test, y_train, y_test, train_df["journey_id"].to_numpy()


if __name__ == "__main__":
    written = build_processed_datasets()
    for name, path in written.items():
        print(f"{name}: {len(pd.read_csv(path))} filas -> {path.relative_to(config.REPO_ROOT)}")
