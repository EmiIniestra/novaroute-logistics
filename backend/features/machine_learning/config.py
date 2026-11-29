"""Configuracion central del modulo de Machine Learning de NovaRoute Logistics.

Todas las rutas se calculan a partir de la raiz del repositorio para que el
modulo funcione igual desde pytest, notebooks o Streamlit, sin importar el
directorio de trabajo actual.
"""

from pathlib import Path

# --------------------------------------------------------------------------
# Rutas del proyecto
# --------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[3]
BACKEND_DIR = REPO_ROOT / "backend"
DATA_DIR = BACKEND_DIR / "data"

CITY_GRAPH_PATH = DATA_DIR / "city_graph.json"

DATASETS_DIR = DATA_DIR / "datasets"
RAW_DIR = DATASETS_DIR / "raw"
PROCESSED_DIR = DATASETS_DIR / "processed"

RAW_DELIVERIES_PATH = RAW_DIR / "deliveries_raw.csv"
RAW_JOURNEYS_PATH = RAW_DIR / "journeys_raw.csv"
PROCESSED_DELIVERIES_PATH = PROCESSED_DIR / "deliveries_processed.csv"
PROCESSED_JOURNEYS_PATH = PROCESSED_DIR / "journeys_processed.csv"

MODELS_DIR = DATA_DIR / "ml_models"
# Resultados de las ejecuciones (métricas, perfiles y salidas de PySpark en JSON/CSV).
REPORTS_DIR = DATA_DIR / "ml_results"
# Gráficas generadas localmente: la carpeta está en .gitignore para no versionar imágenes.
FIGURES_DIR = REPORTS_DIR / "figures"

# --------------------------------------------------------------------------
# Reproducibilidad
# --------------------------------------------------------------------------
RANDOM_SEED = 42

# --------------------------------------------------------------------------
# Parametros del generador de datos sinteticos
# --------------------------------------------------------------------------
N_JOURNEYS = 300                 # una jornada por dia laborable (lunes a sabado)
FIRST_JOURNEY_DATE = "2026-01-05"  # lunes
MIN_STOPS, MAX_STOPS = 3, 8      # clientes visitados por jornada (hay 8 clientes)
START_HOUR_RANGE = (8.0, 10.0)   # salida del centro de distribucion
DISTRIBUTION_CENTER = "CD"

TRAFFIC_LEVELS = ["low", "medium", "high"]
WEATHER_TYPES = ["clear", "rain"]
TRAFFIC_FACTOR = {"low": 1.00, "medium": 1.25, "high": 1.60}
WEATHER_FACTOR = {"clear": 1.00, "rain": 1.15}

# Proporciones de defectos inyectados en el dataset crudo (para ejercitar
# el analisis de calidad y la limpieza).
MISSING_RATE_WEATHER = 0.03
MISSING_RATE_WEIGHT = 0.02
N_DUPLICATED_ROWS = 6

# --------------------------------------------------------------------------
# Variables del modelo supervisado
# --------------------------------------------------------------------------
TARGET = "time_min"

NUMERIC_FEATURES = [
    "distance_km",
    "base_time_min",
    "hops",
    "departure_hour",
    "day_of_week",
    "stop_order",
    "package_count",
    "package_weight_kg",
]
CATEGORICAL_FEATURES = ["traffic_level", "weather"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Variables para el analisis no supervisado (nivel jornada)
CLUSTER_FEATURES = [
    "total_distance_km",
    "total_time_min",
    "n_stops",
    "start_hour",
    "total_packages",
]

TEST_SIZE = 0.20
CV_FOLDS = 5
