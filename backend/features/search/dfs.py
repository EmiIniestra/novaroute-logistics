import time

from backend.models.algorithm_result import AlgorithmResult
from backend.utils.path_metrics import calculate_path_metrics

def dfs(graph, start, goal):
    start_time = time.perf_counter()

    node_ids = {node["id"] for node in graph["nodes"]}

    if start not in node_ids:
        raise ValueError(f"Invalid start node: {start}")

    if goal not in node_ids:
        raise ValueError(f"Invalid goal node: {goal}")

    stack = [[start]]
    visited = set()
    explored_nodes = 0

    while stack:
        path = stack.pop()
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
                algorithm="DFS",
                start_node=start,
                goal_node=goal,
                cost_metric="hops",
                path=path,
                distance_km=distance_km,
                time_min=time_min,
                explored_nodes=explored_nodes,
                execution_ms=execution_ms,
                success=True,
                message="Route found"
            )
        neighbors = []
        for edge in graph["edges"]:
            if edge["from"] == current:
                neighbors.append(edge["to"])
            elif edge["to"] == current:
                neighbors.append(edge["from"])

        for neighbor in reversed(neighbors):
            if neighbor not in visited:
                new_path = path + [neighbor]
                stack.append(new_path)
    end_time = time.perf_counter()
    execution_ms = (end_time - start_time) * 1000
    return AlgorithmResult(
                algorithm="DFS",
                start_node=start,
                goal_node=goal,
                cost_metric="hops",
                path=[],
                distance_km=0.0,
                time_min=0.0,
                explored_nodes=explored_nodes,
                execution_ms=execution_ms,
                success=False,
                message="No route found"
            )
