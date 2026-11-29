from collections import deque
from backend.models.algorithm_result import AlgorithmResult
from backend.utils.path_metrics import calculate_path_metrics
import time


def bfs(graph, start, goal):
    start_time = time.perf_counter()
    node_ids = {node["id"] for node in graph["nodes"]}
    if start not in node_ids:
        raise ValueError(f"Invalid start node: {start}")

    if goal not in node_ids:
        raise ValueError(f"Invalid goal node: {goal}")
    queue = deque([[start]])
    visited = set() #aqui se crea el conjunto donde guardaremos los nodos que el bfs a creado 
    explored_nodes = 0   #sera el contador 

    while queue:
        path = queue.popleft()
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
                algorithm="BFS",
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


        for edge in graph["edges"]:
           neighbor = None

           if edge["from"] == current:
                neighbor = edge["to"]
                
           elif edge["to"] == current:
                neighbor = edge["from"]

           if neighbor is not None and neighbor not in visited:
                new_path = path + [neighbor]
                queue.append(new_path)

    end_time = time.perf_counter()
    execution_ms = (end_time - start_time) * 1000

    return AlgorithmResult(
        algorithm="BFS",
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