"""Estructuras de salida del módulo de ML.

No define clases propias: reutiliza los contratos oficiales de
``backend/contracts/contracts.py`` para que Streamlit e inference.py usen
exactamente las mismas clases.
"""

from backend.contracts.contracts import (
    ClusterResult,
    InvalidInputError,
    ModelNotFoundError,
    PredictionResult,
)

__all__ = [
    "PredictionResult",
    "ClusterResult",
    "InvalidInputError",
    "ModelNotFoundError",
]
