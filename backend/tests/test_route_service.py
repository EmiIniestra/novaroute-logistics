import pytest

from backend.controllers.route_controller import RouteController
from backend.database.repositories.result_repository import ResultRepository
from backend.services.route_service import RouteService

CONTRACT_KEYS = {
    "algorithm", "start_node", "goal_node", "cost_metric", "path",
    "distance_km", "time_min", "explored_nodes", "execution_ms",
    "success", "message",
}


def make_controller():
    """Controlador sin MongoDB, para que los tests no escriban en Atlas."""
    controller = RouteController()
    controller.service = RouteService(result_repo=ResultRepository(None))
    return controller


def test_valid_route_returns_contract_keys():
    result = make_controller().search_route("BFS", "CD", "C3")
    assert CONTRACT_KEYS.issubset(result.keys())
    assert result["success"] is True
    assert result["path"][0] == "CD"


def test_same_start_and_goal():
    result = make_controller().search_route("BFS", "CD", "CD")
    assert result["path"] == ["CD"]


def test_other_cost_metric():
    result = make_controller().search_route("UCS", "CD", "C3", "time_min")
    assert result["cost_metric"] == "time_min"


def test_invalid_goal_raises_value_error():
    with pytest.raises(ValueError):
        make_controller().search_route("BFS", "CD", "C100")


def test_invalid_start_raises_value_error():
    with pytest.raises(ValueError):
        make_controller().search_route("BFS", "C100", "C3")


def test_unknown_algorithm_raises_value_error():
    with pytest.raises(ValueError):
        make_controller().search_route("XYZ", "CD", "C3")


def test_bfs_is_real_result():
    result = make_controller().search_route("BFS", "CD", "C3")
    assert result["message"] == "Route found"
    assert result["path"][0] == "CD" and result["path"][-1] == "C3"
    assert result["distance_km"] > 0


def test_dfs_is_real_result():
    result = make_controller().search_route("DFS", "CD", "C3")
    assert result["success"] is True
    assert result["path"][-1] == "C3"