"""Random Forest Regressor para predecir ``time_min``.

Entrena 300 árboles con muestras y subconjuntos de variables aleatorios y
promedia sus predicciones, lo que reduce la varianza de un solo árbol. Es el
modelo predeterminado de la API de inferencia.
"""

from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from backend.features.machine_learning import config
from backend.features.machine_learning.preprocessing import build_preprocessor

NAME = "random_forest"
N_ESTIMATORS = 300
PARAM_GRID = {
    "model__max_depth": [None, 8, 12],
    "model__min_samples_leaf": [1, 3, 5],
    "model__max_features": [1.0, 0.5],
}


def build_pipeline(seed: int = config.RANDOM_SEED) -> Pipeline:
    """Preprocesamiento sin escalado + RandomForestRegressor."""
    return Pipeline([("preprocess", build_preprocessor(scale_numeric=False)),
                     ("model", RandomForestRegressor(n_estimators=N_ESTIMATORS, random_state=seed,
                                                     n_jobs=-1))])
