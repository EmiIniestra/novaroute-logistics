import pytest

from backend.utils.graph_loader import load_graph
from backend.features.search.astar import astar
from backend.features.search.ucs import ucs


def test_astar_valid_route():
    graph = load_graph("backend/data/city_graph.json")

    result = astar(graph, "CD", "C3")

    assert result.success is True
    assert result.algorithm == "A*"
    assert result.start_node == "CD"
    assert result.goal_node == "C3"
    assert result.cost_metric == "distance_km"

    assert result.path == ["CD", "I3", "I4", "I5", "C3"]
    assert round(result.distance_km, 1) == 14.5
    assert result.time_min == 27.0
    assert result.explored_nodes > 0
    assert result.execution_ms >= 0

def test_astar_invalid_node():
    graph = load_graph("backend/data/city_graph.json")

    with pytest.raises(ValueError):
        astar(graph, "CD", "C100")


def test_astar_unreachable_goal():
    graph = load_graph("backend/data/city_graph.json")

    test_graph = {
        "nodes": graph["nodes"],
        "edges": [
            edge for edge in graph["edges"]
            if edge["from"] != "C3" and edge["to"] != "C3"
        ]
    }

    result = astar(test_graph, "CD", "C3")

    assert result.success is False
    assert result.path == []
    assert result.distance_km == 0.0
    assert result.time_min == 0.0
    assert result.message == "No route found"

def test_astar_matches_ucs_cost():
    graph = load_graph("backend/data/city_graph.json")

    ucs_result = ucs(graph, "CD", "C3")
    astar_result = astar(graph, "CD", "C3")

    assert round(ucs_result.distance_km, 1) == round(astar_result.distance_km, 1)