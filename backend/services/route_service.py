from dataclasses import asdict
from pathlib import Path

from backend.database.mongo_connection import get_database
from backend.database.repositories.result_repository import ResultRepository
from backend.features.search.bfs import bfs
from backend.features.search.dfs import dfs
from backend.utils.graph_loader import load_graph

GRAPH_PATH = Path(__file__).resolve().parents[1] / "data" / "city_graph.json"

ALGORITHMS = ["BFS", "DFS", "UCS", "A*"]
COST_METRICS = ["hops", "distance_km", "time_min"]

# Algoritmos ya entregados por Emilio. Cuando existan UCS/A*, se agregan aqui.
IMPLEMENTED = {
    "BFS": lambda graph, s, g, metric: bfs(graph, s, g),
    "DFS": lambda graph, s, g, metric: dfs(graph, s, g),
}


class RouteService:
    """Coordina las busquedas de ruta. No contiene algoritmos."""

    def __init__(self, graph_path=GRAPH_PATH, result_repo=None):
        self.graph = load_graph(graph_path)
        self.result_repo = result_repo or ResultRepository(get_database())

    def get_nodes(self):
        return self.graph["nodes"]

    def search_route(self, algorithm, start, goal, cost_metric="distance_km"):
        node_ids = {node["id"] for node in self.graph["nodes"]}
        if start not in node_ids:
            raise ValueError(f"Invalid start node: {start}")
        if goal not in node_ids:
            raise ValueError(f"Invalid goal node: {goal}")
        if algorithm not in ALGORITHMS:
            raise ValueError(f"Unknown algorithm: {algorithm}")

        if algorithm in IMPLEMENTED:
            result = asdict(IMPLEMENTED[algorithm](self.graph, start, goal, cost_metric))
            self.result_repo.save(dict(result))
            return result

        # PLACEHOLDER: UCS y A* aun no estan integrados (no se guardan)
        return {
            "algorithm": algorithm,
            "start_node": start,
            "goal_node": goal,
            "cost_metric": cost_metric,
            "path": [start] if start == goal else [start, goal],
            "distance_km": 0.0,
            "time_min": 0.0,
            "explored_nodes": 0,
            "execution_ms": 0.0,
            "success": True,
            "message": "PLACEHOLDER - resultado simulado",
        }

    def get_history(self, limit=20):
        return self.result_repo.find_recent(limit)

    @property
    def persistence_available(self):
        return self.result_repo.available