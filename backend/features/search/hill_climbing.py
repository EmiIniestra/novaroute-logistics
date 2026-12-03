import time

from backend.models.algorithm_result import AlgorithmResult
from backend.utils.path_metrics import calculate_path_metrics
from backend.features.search.heuristics import euclidean_heuristic


def hill_climbing(
    graph,
    start,
    goal,
    heuristic="euclidean"
):
    start_time = time.perf_counter()

    node_ids = {node["id"] for node in graph["nodes"]}

    if start not in node_ids:
        raise ValueError(f"Invalid start node: {start}")

    if goal not in node_ids:
        raise ValueError(f"Invalid goal node: {goal}")

    current = start
    path = [start]
    visited = set()
    explored_nodes = 0

    while True:
        visited.add(current)
        explored_nodes += 1

        if current == goal:
            distance_km, time_min, hops = calculate_path_metrics(graph, path)

            end_time = time.perf_counter()
            execution_ms = (end_time - start_time) * 1000

            return AlgorithmResult(
                algorithm="Hill Climbing",
                start_node=start,
                goal_node=goal,
                cost_metric="euclidean",
                path=path,
                distance_km=distance_km,
                time_min=time_min,
                explored_nodes=explored_nodes,
                execution_ms=execution_ms,
                success=True,
                message="Route found"
            )
        
        current_heuristic = euclidean_heuristic(
            graph,
            current,
            goal
        )

        best_neighbor = None
        best_heuristic = current_heuristic

        for edge in graph["edges"]:
            neighbor = None

            if edge["from"] == current:
                neighbor = edge["to"]

            elif edge["to"] == current:
                neighbor = edge["from"]

            if neighbor is not None and neighbor not in visited:
                neighbor_heuristic = euclidean_heuristic(
                    graph,
                    neighbor,
                    goal
                )

                if neighbor_heuristic < best_heuristic:
                        best_neighbor = neighbor
                        best_heuristic = neighbor_heuristic

        if best_neighbor is None:
                end_time = time.perf_counter()
                execution_ms = (end_time - start_time) * 1000

                distance_km, time_min, hops = calculate_path_metrics(graph, path)

                return AlgorithmResult(
                    algorithm="Hill Climbing",
                    start_node=start,
                    goal_node=goal,
                    cost_metric="euclidean",
                    path=path,
                    distance_km=distance_km,
                    time_min=time_min,
                    explored_nodes=explored_nodes,
                    execution_ms=execution_ms,
                    success=False,
                    message="Local optimum reached"
                )
        
        current = best_neighbor
        path.append(current)



    