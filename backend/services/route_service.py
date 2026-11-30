from pathlib import Path

from backend.utils.graph_loader import load_graph

GRAPH_PATH = Path(__file__).resolve().parents[1] / "data" / "city_graph.json"

ALGORITHMS = ["BFS", "DFS", "UCS", "A*"]
COST_METRICS = ["hops", "distance_km", "time_min"]


class RouteService:
    """Coordina las busquedas de ruta. No contiene algoritmos."""

    def __init__(self, graph_path=GRAPH_PATH):
        self.graph = load_graph(graph_path)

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

        # PLACEHOLDER: despues se reemplaza por la feature real (BFS, DFS...)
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