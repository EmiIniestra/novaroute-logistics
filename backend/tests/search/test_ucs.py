import pytest

from backend.utils.graph_loader import load_graph
from backend.features.search.ucs import ucs


def test_ucs_valid_route():
    graph = load_graph("backend/data/city_graph.json")

    result = ucs(graph, "CD", "C3")

    assert result.success is True
    assert result.algorithm == "UCS"
    assert result.start_node == "CD"
    assert result.goal_node == "C3"
    assert result.cost_metric == "distance_km"


    assert result.path == ["CD", "I3", "I4", "I5", "C3"]
    assert round(result.distance_km, 1) == 14.5
    assert result.time_min == 27.0
    assert result.explored_nodes > 0
    assert result.execution_ms >= 0


def test_ucs_invalid_node():
    graph = load_graph("backend/data/city_graph.json")

    with pytest.raises(ValueError):
        ucs(graph, "CD", "C100")


        
def test_ucs_unreachable_goal():
    graph = load_graph("backend/data/city_graph.json")

    test_graph = {
        "nodes": graph["nodes"],
        "edges": [
            edge for edge in graph["edges"]
            if edge["from"] != "C3" and edge["to"] != "C3"
        ]
    }

    result = ucs(test_graph, "CD", "C3")

    assert result.success is False
    assert result.path == []
    assert result.distance_km == 0.0
    assert result.time_min == 0.0
    assert result.message == "No route found"



def test_ucs_minimizes_time():
    graph = load_graph("backend/data/city_graph.json")

    result = ucs(
        graph,
        "CD",
        "C3",
        cost_metric="time_min"
    )

    assert result.success is True
    assert result.cost_metric == "time_min"
    assert result.path == ["CD", "I1", "I2", "I5", "C3"]
    assert result.time_min == 26.0
    assert round(result.distance_km, 1) == 15.4