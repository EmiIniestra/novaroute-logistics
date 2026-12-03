"""Contratos compartidos de NovaRoute Logistics.

Este archivo es el punto oficial para las estructuras que intercambian los
módulos (ver docs/data_contract.md). Por ahora contiene la parte del módulo de
Datos y Machine Learning; las estructuras de los demás módulos (Node, Edge,
Delivery, Vehicle, Journey, AlgorithmResult, GeneticResult, ...) las agregan
sus responsables sin modificar las existentes.
"""

from dataclasses import asdict, dataclass, field

__all__ = [
    "PredictionResult",
    "ClusterResult",
    "InvalidInputError",
    "ModelNotFoundError",
]


# --------------------------------------------------------------------------
# Excepciones del módulo de Machine Learning
# --------------------------------------------------------------------------
class InvalidInputError(ValueError):
    """La entrada no cumple el esquema esperado por los modelos."""


class ModelNotFoundError(FileNotFoundError):
    """El archivo .joblib solicitado no existe; ejecutar el pipeline de entrenamiento."""


# --------------------------------------------------------------------------
# Resultados del módulo de Machine Learning
# Mismo estilo que AlgorithmResult: dataclass plana con success y message.
# --------------------------------------------------------------------------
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
