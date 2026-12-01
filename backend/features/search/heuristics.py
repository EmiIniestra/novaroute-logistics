import math


def euclidean_heuristic(graph, current, goal):
    current_node = None
    goal_node = None

    for node in graph["nodes"]:
        if node["id"] == current:
            current_node = node

        if node["id"] == goal:
            goal_node = node

    if current_node is None or goal_node is None:
        raise ValueError("Node not found")

    dx = goal_node["x"] - current_node["x"]
    dy = goal_node["y"] - current_node["y"]

    return math.sqrt(dx ** 2 + dy ** 2)