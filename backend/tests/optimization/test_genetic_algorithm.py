import pytest
import random

from backend.utils.graph_loader import load_graph

from backend.features.optimization.genetic_algorithm import (
    genetic_algorithm,
    ordered_crossover,
    mutate,
)

def test_genetic_algorithm_valid_result():
    graph = load_graph("backend/data/city_graph.json")

    destinations = ["C1", "C3", "C5", "C7"]

    result = genetic_algorithm(
        graph,
        "CD",
        destinations,
        population_size=20,
        generations=20,
        mutation_rate=0.05,
        seed=42
    )

    assert result.success is True
    assert result.algorithm == "Genetic Algorithm"
    assert result.start_node == "CD"


    assert sorted(result.visit_order) == sorted(destinations)
    assert len(result.visit_order) == len(destinations)
    assert len(set(result.visit_order)) == len(destinations)

    assert result.full_path[0] == "CD"
    assert result.full_path[-1] == "CD"

    assert result.distance_km > 0
    assert result.time_min > 0
    assert result.fitness > 0

    assert result.generations == 20
    assert result.population_size == 20
    assert result.execution_ms >= 0




def test_genetic_algorithm_reproducible_seed():
    graph = load_graph("backend/data/city_graph.json")

    destinations = ["C1", "C3", "C5", "C7"]

    result1 = genetic_algorithm(
        graph,
        "CD",
        destinations,
        population_size=20,
        generations=20,
        mutation_rate=0.05,
        seed=42
    )

    result2 = genetic_algorithm(
        graph,
        "CD",
        destinations,
        population_size=20,
        generations=20,
        mutation_rate=0.05,
        seed=42
    )

    assert result1.visit_order == result2.visit_order
    assert result1.full_path == result2.full_path
    assert result1.distance_km == result2.distance_km
    assert result1.time_min == result2.time_min
    assert result1.fitness == result2.fitness



def test_genetic_algorithm_duplicate_destinations():
    graph = load_graph("backend/data/city_graph.json")

    with pytest.raises(ValueError):
        genetic_algorithm(
            graph,
            "CD",
            ["C1", "C3", "C1"],
            seed=42
        )


def test_genetic_algorithm_invalid_destination():
    graph = load_graph("backend/data/city_graph.json")

    with pytest.raises(ValueError):
        genetic_algorithm(
            graph,
            "CD",
            ["C1", "C100", "C5"],
            seed=42
        )


def test_genetic_algorithm_invalid_weights():
    graph = load_graph("backend/data/city_graph.json")

    with pytest.raises(ValueError):
        genetic_algorithm(
            graph,
            "CD",
            ["C1", "C3", "C5"],
            distance_weight=0.8,
            time_weight=0.5,
            seed=42
        )


def test_ordered_crossover_preserves_destinations():
    parent1 = ["C1", "C3", "C5", "C7"]
    parent2 = ["C5", "C7", "C1", "C3"]

    rng = random.Random(42)

    child = ordered_crossover(
        parent1,
        parent2,
        rng
    )

    assert sorted(child) == sorted(parent1)
    assert len(child) == len(parent1)
    assert len(set(child)) == len(parent1)



def test_mutation_preserves_destinations():
    individual = ["C1", "C3", "C5", "C7"]

    rng = random.Random(42)

    mutated = mutate(
        individual,
        mutation_rate=1.0,
        rng=rng
    )

    assert sorted(mutated) == sorted(individual)
    assert len(mutated) == len(individual)
    assert len(set(mutated)) == len(individual)