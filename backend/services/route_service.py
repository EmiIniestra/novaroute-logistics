from dataclasses import asdict
from pathlib import Path

from backend.database.mongo_connection import get_database
from backend.database.repositories.journey_repository import JourneyRepository
from backend.database.repositories.result_repository import ResultRepository
from backend.features.optimization.genetic_algorithm import genetic_algorithm
from backend.features.search.astar import astar
from backend.features.search.bfs import bfs
from backend.features.search.dfs import dfs
from backend.features.search.hill_climbing import hill_climbing
from backend.features.search.ucs import ucs
from backend.utils.graph_loader import load_graph

GRAPH_PATH = Path(__file__).resolve().parents[1] / "data" / "city_graph.json"

ALGORITHMS = ["BFS", "DFS", "UCS", "A*", "Hill Climbing"]
COST_METRICS = ["hops", "distance_km", "time_min"]
WEIGHTED_ALGORITHMS = {"UCS", "A*"}

IMPLEMENTED = {
    "BFS": lambda graph, s, g, metric: bfs(graph, s, g),
    "DFS": lambda graph, s, g, metric: dfs(graph, s, g),
    "UCS": lambda graph, s, g, metric: ucs(graph, s, g, metric),
    "A*": lambda graph, s, g, metric: astar(graph, s, g, metric),
    "Hill Climbing": lambda graph, s, g, metric: hill_climbing(graph, s, g),
}


class RouteService:
    """Coordina las busquedas y la optimizacion. No contiene algoritmos."""

    def __init__(self, graph_path=GRAPH_PATH, result_repo=None, journey_repo=None):
        self.graph = load_graph(graph_path)
        db = None
        if result_repo is None or journey_repo is None:
            db = get_database()
        self.result_repo = result_repo if result_repo is not None else ResultRepository(db)
        self.journey_repo = journey_repo if journey_repo is not None else JourneyRepository(db)

    def get_nodes(self):
        return self.graph["nodes"]

    def get_client_ids(self):
        return [n["id"] for n in self.graph["nodes"] if n["type"] == "client"]

    def _node_ids(self):
        return {node["id"] for node in self.graph["nodes"]}

    def search_route(self, algorithm, start, goal, cost_metric="distance_km"):
        node_ids = self._node_ids()
        if start not in node_ids:
            raise ValueError(f"Invalid start node: {start}")
        if goal not in node_ids:
            raise ValueError(f"Invalid goal node: {goal}")
        if algorithm not in ALGORITHMS:
            raise ValueError(f"Unknown algorithm: {algorithm}")
        if algorithm in WEIGHTED_ALGORITHMS and cost_metric not in ("distance_km", "time_min"):
            raise ValueError(f"{algorithm} usa la metrica distance_km o time_min")

        result = asdict(IMPLEMENTED[algorithm](self.graph, start, goal, cost_metric))
        self.result_repo.save(dict(result))
        return result

    def optimize_journey(self, start, destinations, distance_weight=0.5, time_weight=0.5,
                         population_size=100, generations=200, mutation_rate=0.05, seed=None):
        node_ids = self._node_ids()
        if start not in node_ids:
            raise ValueError(f"Invalid start node: {start}")
        if not destinations:
            raise ValueError("Selecciona al menos un cliente")
        for d in destinations:
            if d not in node_ids:
                raise ValueError(f"Invalid destination node: {d}")

        result = asdict(genetic_algorithm(
            self.graph, start, list(destinations),
            distance_weight=distance_weight, time_weight=time_weight,
            population_size=population_size, generations=generations,
            mutation_rate=mutation_rate, seed=seed))
        self.journey_repo.save(dict(result))
        return result

    def get_history(self, limit=20):
        return self.result_repo.find_recent(limit)

    def get_journeys(self, limit=20):
        return self.journey_repo.find_recent(limit)

    @property
    def persistence_available(self):
        return self.result_repo.available