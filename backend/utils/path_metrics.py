def calculate_path_metrics(graph, path):
    total_distance = 0.0
    total_time = 0.0

    for i in range(len(path) - 1):
        current = path[i]
        next_node = path[i + 1]

        for edge in graph["edges"]:
            if (
                (edge["from"] == current and edge["to"] == next_node)
                or
                (edge["from"] == next_node and edge["to"] == current)
            ):
                total_distance += edge["distance_km"]
                total_time += edge["time_min"]
                break

    hops = len(path) - 1

    return total_distance, total_time, hops