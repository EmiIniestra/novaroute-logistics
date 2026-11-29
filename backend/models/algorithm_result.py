from dataclasses import dataclass


@dataclass
class AlgorithmResult:
    algorithm: str
    start_node: str
    goal_node: str
    cost_metric: str

    path: list

    distance_km: float
    time_min: float

    explored_nodes: int
    execution_ms: float

    success: bool
    message: str