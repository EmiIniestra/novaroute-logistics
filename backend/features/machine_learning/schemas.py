"""Estructuras de salida del modulo de ML.

Siguen el mismo estilo que ``backend/models/algorithm_result.py`` (dataclass
plana con ``success`` y ``message``) para que Streamlit las muestre de forma
homogenea junto a los resultados de los algoritmos de busqueda.
"""

from dataclasses import asdict, dataclass, field


class InvalidInputError(ValueError):
    """La entrada no cumple el esquema esperado por los modelos."""


class ModelNotFoundError(FileNotFoundError):
    """El archivo .joblib solicitado no existe; ejecutar el entrenamiento."""


@dataclass
class PredictionResult:
    model: str                 # "knn" | "decision_tree" | "random_forest"
    predicted_time_min: float  # tiempo estimado del tramo, en minutos
    input_features: dict = field(default_factory=dict)
    success: bool = True
    message: str = "Prediction completed"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ClusterResult:
    cluster: int
    profile_name: str
    pca_coordinates: list      # [PC1, PC2]
    input_features: dict = field(default_factory=dict)
    success: bool = True
    message: str = "Cluster assigned"

    def to_dict(self) -> dict:
        return asdict(self)
