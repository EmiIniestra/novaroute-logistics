import time
import heapq

from backend.models.algorithm_result import AlgorithmResult
from backend.utils.path_metrics import calculate_path_metrics
from backend.features.search.heuristics import euclidean_heuristic

def astar(
    graph,
    start,
    goal,
    cost_metric="distance_km",
    heuristic="euclidean"
):
    start_time = time.perf_counter()

    node_ids = {node["id"] for node in graph["nodes"]}

    if start not in node_ids:
        raise ValueError(f"Invalid start node: {start}")

    if goal not in node_ids:
        raise ValueError(f"Invalid goal node: {goal}")

    priority_queue = []

    heapq.heappush(
        priority_queue,
        (0, 0, [start])
    )

    visited = set()
    explored_nodes = 0

    while priority_queue:
        priority, current_cost, path = heapq.heappop(priority_queue)
        current = path[-1]

        if current in visited:
            continue

        visited.add(current)
        explored_nodes += 1

        if current == goal:
            distance_km, time_min, hops = calculate_path_metrics(graph, path)

            end_time = time.perf_counter()
            execution_ms = (end_time - start_time) * 1000

            return AlgorithmResult(
                algorithm="A*",
                start_node=start,
                goal_node=goal,
                cost_metric=cost_metric,
                path=path,
                distance_km=distance_km,
                time_min=time_min,
                explored_nodes=explored_nodes,
                execution_ms=execution_ms,
                success=True,
                message="Route found"
            )

        for edge in graph["edges"]:
           neighbor = None

           if edge["from"] == current:
                neighbor = edge["to"]

           elif edge["to"] == current:
                neighbor = edge["from"]

           if neighbor is not None and neighbor not in visited:
              new_cost = current_cost + edge[cost_metric]


              heuristic_cost = euclidean_heuristic(
                graph,
                neighbor,
                goal
                )

              priority= new_cost + heuristic_cost

              new_path = path + [neighbor]

              heapq.heappush(
                    priority_queue,
                (
                        priority,
                        new_cost,
                        new_path
                    )
                )
            
    end_time = time.perf_counter()
    execution_ms = (end_time - start_time) * 1000

    return AlgorithmResult(
        algorithm="A*",
        start_node=start,
        goal_node=goal,
        cost_metric=cost_metric,
        path=[],
        distance_km=0.0,
        time_min=0.0,
        explored_nodes=explored_nodes,
        execution_ms=execution_ms,
        success=False,
        message="No route found"
    )
              
