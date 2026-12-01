"""Contratos compartidos y protección del grafo oficial."""

import hashlib
import json
import py_compile

import pytest

from backend.contracts import contracts
from backend.features.machine_learning import config, schemas

# Huella del contenido de city_graph.json aprobado en develop (independiente de CRLF/LF).
# Si el equipo cambia el grafo a propósito: actualizar este valor y regenerar los datos
# con `python -m backend.features.machine_learning.pipeline`.
OFFICIAL_GRAPH_SHA256 = "6bb84c73f9472520e38c9e185490624ea7b0e146c56d53dec6997659d896b877"


def _graph_hash(graph: dict) -> str:
    canonical = json.dumps(graph, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# ---------------------------- caso correcto ----------------------------
def test_city_graph_was_not_modified():
    graph = json.loads(config.CITY_GRAPH_PATH.read_text(encoding="utf-8"))
    assert len(graph["nodes"]) == 15
    assert len(graph["edges"]) == 24
    assert _graph_hash(graph) == OFFICIAL_GRAPH_SHA256


def test_contracts_file_compiles():
    py_compile.compile(contracts.__file__, doraise=True)


def test_schemas_reuses_official_contracts():
    for name in ("PredictionResult", "ClusterResult", "InvalidInputError", "ModelNotFoundError"):
        assert getattr(schemas, name) is getattr(contracts, name)


# ----------------------------- caso limite -----------------------------
def test_results_are_serializable():
    pred = contracts.PredictionResult(model="knn", predicted_time_min=10.0)
    clus = contracts.ClusterResult(cluster=0, profile_name="Jornadas cortas", pca_coordinates=[0.0, 0.0])
    json.dumps(pred.to_dict())
    json.dumps(clus.to_dict())
    assert pred.success and clus.success


# ----------------------------- caso de error ----------------------------
def test_exceptions_hierarchy():
    with pytest.raises(ValueError):
        raise contracts.InvalidInputError("entrada inválida")
    with pytest.raises(FileNotFoundError):
        raise contracts.ModelNotFoundError("falta el modelo")


def test_graph_hash_detects_changes():
    graph = json.loads(config.CITY_GRAPH_PATH.read_text(encoding="utf-8"))
    graph["edges"][0]["distance_km"] += 1
    assert _graph_hash(graph) != OFFICIAL_GRAPH_SHA256
