"""KNN Regressor para predecir ``time_min``.

Promedia el tiempo de las k entregas más parecidas del entrenamiento. Requiere
escalar las variables numéricas porque la similitud se mide con distancia
euclidiana.
"""

from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline

from backend.features.machine_learning.preprocessing import build_preprocessor

NAME = "knn"
PARAM_GRID = {
    "model__n_neighbors": [3, 5, 7, 9, 11, 15, 21],
    "model__weights": ["uniform", "distance"],
}


def build_pipeline() -> Pipeline:
    """Preprocesamiento con escalado + KNeighborsRegressor."""
    return Pipeline([("preprocess", build_preprocessor(scale_numeric=True)),
                     ("model", KNeighborsRegressor())])
