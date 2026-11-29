import pytest

from backend.utils.graph_loader import load_graph
from backend.features.search.dfs import dfs

def test_dfs_valid_route():
    graph = load_graph("backend/data/city_graph.json")

    result = dfs(graph, "CD", "C3")

    assert result.success is True
    assert result.algorithm == "DFS"
    assert result.start_node == "CD"
    assert result.goal_node == "C3"
    assert result.cost_metric == "hops"

    assert result.path == ["CD", "I1", "I2", "C2", "I5", "C3"]
    assert result.distance_km == 19.6
    assert result.time_min == 32.0
    assert result.explored_nodes > 0
    assert result.execution_ms >= 0

def test_dfs_invalid_node():
    graph = load_graph("backend/data/city_graph.json")

    with pytest.raises(ValueError):
        dfs(graph, "CD", "C100")

def test_dfs_unreachable_goal():
    graph = load_graph("backend/data/city_graph.json")

    test_graph = {
        "nodes": graph["nodes"],
        "edges": [
            edge for edge in graph["edges"]
            if edge["from"] != "C3" and edge["to"] != "C3"
        ]
    }

    result = dfs(test_graph, "CD", "C3")

    assert result.success is False
    assert result.path == []
    assert result.distance_km == 0.0
    assert result.time_min == 0.0
    assert result.message == "No route found"