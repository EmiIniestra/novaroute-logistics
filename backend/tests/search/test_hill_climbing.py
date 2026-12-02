import pytest

from backend.utils.graph_loader import load_graph
from backend.features.search.hill_climbing import hill_climbing

def test_hill_climbing_valid_route():
    graph = load_graph("backend/data/city_graph.json")

    result = hill_climbing(graph, "CD", "C3")

    assert result.success is True
    assert result.algorithm == "Hill Climbing"
    assert result.start_node == "CD"
    assert result.goal_node == "C3"
    assert result.cost_metric == "euclidean"

    assert result.path == ["CD", "I1", "I2", "I5", "C3"]
    assert round(result.distance_km, 1) == 15.4
    assert result.time_min == 26.0
    assert result.explored_nodes > 0
    assert result.execution_ms >= 0


def test_hill_climbing_invalid_node():
    graph = load_graph("backend/data/city_graph.json")

    with pytest.raises(ValueError):
        hill_climbing(graph, "CD", "C100")


def test_hill_climbing_local_optimum():
    graph = load_graph("backend/data/city_graph.json")

    result = hill_climbing(graph, "C3", "C4")

    assert result.success is False
    assert result.path == ["C3"]
    assert result.message == "Local optimum reached"
    assert result.explored_nodes > 0
    assert result.execution_ms >= 0