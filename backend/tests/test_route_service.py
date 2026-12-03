import pytest

from backend.controllers.route_controller import RouteController
from backend.database.repositories.journey_repository import JourneyRepository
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
    controller.service = RouteService(
        result_repo=ResultRepository(None), journey_repo=JourneyRepository(None))
    return controller


def test_valid_route_returns_contract_keys():
    result = make_controller().search_route("BFS", "CD", "C3")
    assert CONTRACT_KEYS.issubset(result.keys())
    assert result["success"] is True
    assert result["path"][0] == "CD"


def test_same_start_and_goal():
    result = make_controller().search_route("BFS", "CD", "CD")
    assert result["path"] == ["CD"]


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
    assert result["path"][-1] == "C3"
    assert result["distance_km"] > 0


def test_dfs_is_real_result():
    result = make_controller().search_route("DFS", "CD", "C3")
    assert result["success"] is True
    assert result["path"][-1] == "C3"


def test_ucs_by_distance_and_time():
    controller = make_controller()
    by_distance = controller.search_route("UCS", "CD", "C3", "distance_km")
    by_time = controller.search_route("UCS", "CD", "C3", "time_min")
    assert by_distance["success"] and by_time["success"]
    assert by_distance["path"][-1] == "C3" and by_time["path"][-1] == "C3"


def test_astar_is_real_result():
    result = make_controller().search_route("A*", "CD", "C3", "distance_km")
    assert CONTRACT_KEYS.issubset(result.keys())
    assert result["success"] is True


def test_hill_climbing_returns_contract():
    result = make_controller().search_route("Hill Climbing", "CD", "C3")
    assert CONTRACT_KEYS.issubset(result.keys())


def test_ucs_rejects_hops_metric():
    with pytest.raises(ValueError):
        make_controller().search_route("UCS", "CD", "C3", "hops")


def test_genetic_optimizes_journey():
    result = make_controller().optimize_journey(
        "CD", ["C1", "C3", "C5"], 0.5, 0.5, 20, 20, 0.05, 42)
    assert result["success"] is True
    assert sorted(result["visit_order"]) == ["C1", "C3", "C5"]
    assert result["full_path"][0] == "CD"


def test_genetic_without_clients_raises_value_error():
    with pytest.raises(ValueError):
        make_controller().optimize_journey("CD", [])


def test_genetic_invalid_client_raises_value_error():
    with pytest.raises(ValueError):
        make_controller().optimize_journey("CD", ["C100"])