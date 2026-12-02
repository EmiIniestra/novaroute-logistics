from dataclasses import dataclass


@dataclass
class GeneticResult:
    algorithm: str
    start_node: str
    destinations: list
    visit_order: list
    full_path: list
    distance_km: float
    time_min: float
    fitness: float
    generations: int
    population_size: int
    execution_ms: float
    success: bool
    message: str