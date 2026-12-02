import random
import time

from backend.models.genetic_result import GeneticResult
from backend.features.search.ucs import ucs


def build_full_path(graph, start, visit_order):
    full_path = [start]
    total_distance = 0.0
    total_time = 0.0

    route_points = [start] + visit_order + [start]

    for i in range(len(route_points) - 1):
        origin = route_points[i]
        destination = route_points[i + 1]

        segment = ucs(
            graph,
            origin,
            destination,
            cost_metric="distance_km"
        )

        if not segment.success:
            return None

        total_distance += segment.distance_km
        total_time += segment.time_min

        full_path.extend(segment.path[1:])

    return full_path, total_distance, total_time


def calculate_fitness(
    distance_km,
    time_min,
    distance_weight,
    time_weight
):
    weighted_cost = (
        distance_weight * distance_km
        + time_weight * time_min
    )

    return 1.0 / (1.0 + weighted_cost)


def evaluate_individual(
    graph,
    start,
    individual,
    distance_weight,
    time_weight
):
    route_data = build_full_path(
        graph,
        start,
        individual
    )

    if route_data is None:
        return None

    full_path, distance_km, time_min = route_data

    fitness = calculate_fitness(
        distance_km,
        time_min,
        distance_weight,
        time_weight
    )

    return {
        "individual": individual.copy(),
        "full_path": full_path,
        "distance_km": distance_km,
        "time_min": time_min,
        "fitness": fitness
    }


def ordered_crossover(parent1, parent2, rng):
    size = len(parent1)

    if size < 2:
        return parent1.copy()

    start_index, end_index = sorted(
        rng.sample(range(size), 2)
    )

    child = [None] * size

    child[start_index:end_index + 1] = (
        parent1[start_index:end_index + 1]
    )

    remaining = [
        destination
        for destination in parent2
        if destination not in child
    ]

    remaining_index = 0

    for i in range(size):
        if child[i] is None:
            child[i] = remaining[remaining_index]
            remaining_index += 1

    return child


def mutate(individual, mutation_rate, rng):
    mutated = individual.copy()

    if (
        len(mutated) >= 2
        and rng.random() < mutation_rate
    ):
        index1, index2 = rng.sample(
            range(len(mutated)),
            2
        )

        mutated[index1], mutated[index2] = (
            mutated[index2],
            mutated[index1]
        )

    return mutated


def genetic_algorithm(
    graph,
    start,
    destinations,
    distance_weight=0.5,
    time_weight=0.5,
    population_size=100,
    generations=200,
    mutation_rate=0.05,
    seed=None
):
    start_time = time.perf_counter()

    node_ids = {
        node["id"]
        for node in graph["nodes"]
    }

    if start not in node_ids:
        raise ValueError(
            f"Invalid start node: {start}"
        )

    if not destinations:
        raise ValueError(
            "Destinations cannot be empty"
        )

    if len(destinations) != len(set(destinations)):
        raise ValueError(
            "Destinations cannot contain duplicates"
        )

    for destination in destinations:
        if destination not in node_ids:
            raise ValueError(
                f"Invalid destination node: {destination}"
            )

    if abs(
        (distance_weight + time_weight) - 1.0
    ) > 1e-9:
        raise ValueError(
            "distance_weight and time_weight must sum to 1.0"
        )

    if distance_weight < 0 or time_weight < 0:
        raise ValueError(
            "Weights cannot be negative"
        )

    if population_size < 2:
        raise ValueError(
            "population_size must be at least 2"
        )

    if generations < 1:
        raise ValueError(
            "generations must be at least 1"
        )

    if not 0.0 <= mutation_rate <= 1.0:
        raise ValueError(
            "mutation_rate must be between 0.0 and 1.0"
        )

    rng = random.Random(seed)

    population = []

    for _ in range(population_size):
        individual = rng.sample(
            destinations,
            len(destinations)
        )

        population.append(individual)

    best_evaluation = None
    best_fitness_history = []

    for _ in range(generations):
        evaluations = []

        for individual in population:
            evaluation = evaluate_individual(
                graph,
                start,
                individual,
                distance_weight,
                time_weight
            )

            if evaluation is not None:
                evaluations.append(evaluation)

        if not evaluations:
            continue

        evaluations.sort(
            key=lambda item: item["fitness"],
            reverse=True
        )

        generation_best = evaluations[0]

        best_fitness_history.append(
            generation_best["fitness"]
        )

        if (
            best_evaluation is None
            or generation_best["fitness"]
            > best_evaluation["fitness"]
        ):
            best_evaluation = {
                "individual": (
                    generation_best["individual"].copy()
                ),
                "full_path": (
                    generation_best["full_path"].copy()
                ),
                "distance_km": (
                    generation_best["distance_km"]
                ),
                "time_min": (
                    generation_best["time_min"]
                ),
                "fitness": (
                    generation_best["fitness"]
                )
            }

        elite = (
            generation_best["individual"].copy()
        )

        new_population = [elite]

        parent_pool_size = max(
            2,
            len(evaluations) // 2
        )

        parent_pool = [
            evaluation["individual"]
            for evaluation
            in evaluations[:parent_pool_size]
        ]

        while (
            len(new_population)
            < population_size
        ):
            parent1, parent2 = rng.sample(
                parent_pool,
                2
            )

            child = ordered_crossover(
                parent1,
                parent2,
                rng
            )

            child = mutate(
                child,
                mutation_rate,
                rng
            )

            new_population.append(child)

        population = new_population

    end_time = time.perf_counter()
    execution_ms = (
        end_time - start_time
    ) * 1000

    if best_evaluation is None:
        return GeneticResult(
            algorithm="Genetic Algorithm",
            start_node=start,
            destinations=destinations.copy(),
            visit_order=[],
            full_path=[],
            distance_km=0.0,
            time_min=0.0,
            fitness=0.0,
            generations=generations,
            population_size=population_size,
            execution_ms=execution_ms,
            success=False,
            message="No valid solution found"
        )

    return GeneticResult(
        algorithm="Genetic Algorithm",
        start_node=start,
        destinations=destinations.copy(),
        visit_order=(
            best_evaluation["individual"].copy()
        ),
        full_path=(
            best_evaluation["full_path"].copy()
        ),
        distance_km=(
            best_evaluation["distance_km"]
        ),
        time_min=(
            best_evaluation["time_min"]
        ),
        fitness=(
            best_evaluation["fitness"]
        ),
        generations=generations,
        population_size=population_size,
        execution_ms=execution_ms,
        success=True,
        message="Optimization completed"
    )