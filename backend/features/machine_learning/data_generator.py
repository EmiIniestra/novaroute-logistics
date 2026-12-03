"""Generador reproducible de datos SINTETICOS para NovaRoute Logistics.

Simula un historial de jornadas de entrega sobre el grafo oficial del equipo
(``backend/data/city_graph.json``): un vehiculo sale del centro de
distribucion (CD), visita entre 3 y 8 clientes y regresa al CD.

Cada fila del dataset de entregas representa un tramo origen -> cliente.
La distancia, el tiempo nominal (``base_time_min``) y el numero de
conexiones (``hops``) se obtienen del grafo real usando la ruta de menor
distancia entre ambos nodos. La variable objetivo ``time_min`` es el tiempo
*observado* del tramo: tiempo nominal ajustado por trafico y clima, mas el
tiempo de servicio (descarga de paquetes) y ruido aleatorio.

Todos los registros llevan ``is_synthetic = True``.

Uso desde la terminal (en la raiz del repositorio)::

    python -m backend.features.machine_learning.data_generator
"""

from __future__ import annotations

import itertools
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from backend.features.machine_learning import config
from backend.utils.graph_loader import load_graph
from backend.utils.path_metrics import calculate_path_metrics

PEAK_HOURS = {8, 9, 13, 14, 18, 19}
PEAK_TRAFFIC_PROBS = [0.15, 0.40, 0.45]
OFFPEAK_TRAFFIC_PROBS = [0.50, 0.35, 0.15]
RAIN_PROBABILITY = 0.25

DELIVERY_COLUMNS = [
    "delivery_id", "journey_id", "journey_date", "day_of_week", "stop_order",
    "origin_node", "destination_node", "distance_km", "base_time_min", "hops",
    "departure_hour", "traffic_level", "weather", "package_count",
    "package_weight_kg", "time_min", "is_synthetic",
]

JOURNEY_COLUMNS = [
    "journey_id", "journey_date", "day_of_week", "weather", "start_hour",
    "n_stops", "total_packages", "delivery_distance_km", "return_distance_km",
    "total_distance_km", "delivery_time_min", "return_time_min",
    "total_time_min", "end_hour", "route", "is_synthetic",
]


# --------------------------------------------------------------------------
# Utilidades sobre el grafo
# --------------------------------------------------------------------------
def shortest_paths_by_distance(graph: dict) -> dict[tuple[str, str], list[str]]:
    """Calcula la ruta de menor distancia entre todos los pares de nodos.

    Se utiliza Floyd-Warshall solo como herramienta de *preparacion de datos*
    (no forma parte del comparador de algoritmos de busqueda de Emilio).
    El grafo es no dirigido: cada arista se almacena una sola vez.
    """
    nodes = [n["id"] for n in graph["nodes"]]
    dist = {(a, b): (0.0 if a == b else np.inf) for a in nodes for b in nodes}
    nxt = {(a, b): (b if a == b else None) for a in nodes for b in nodes}

    for edge in graph["edges"]:
        a, b, d = edge["from"], edge["to"], float(edge["distance_km"])
        for u, v in ((a, b), (b, a)):
            if d < dist[(u, v)]:
                dist[(u, v)] = d
                nxt[(u, v)] = v

    for k, i, j in itertools.product(nodes, nodes, nodes):
        if dist[(i, k)] + dist[(k, j)] < dist[(i, j)] - 1e-12:
            dist[(i, j)] = dist[(i, k)] + dist[(k, j)]
            nxt[(i, j)] = nxt[(i, k)]

    paths: dict[tuple[str, str], list[str]] = {}
    for i, j in itertools.product(nodes, nodes):
        if nxt[(i, j)] is None:
            continue
        path = [i]
        while path[-1] != j:
            path.append(nxt[(path[-1], j)])
        paths[(i, j)] = path
    return paths


def build_leg_table(graph: dict) -> dict[tuple[str, str], dict]:
    """Devuelve distancia, tiempo nominal y conexiones para cada par de nodos."""
    table = {}
    for (a, b), path in shortest_paths_by_distance(graph).items():
        distance_km, time_min, hops = calculate_path_metrics(graph, path)
        table[(a, b)] = {
            "path": path,
            "distance_km": round(distance_km, 2),
            "base_time_min": round(time_min, 2),
            "hops": hops,
        }
    return table


def client_ids(graph: dict) -> list[str]:
    return [n["id"] for n in graph["nodes"] if n["type"] == "client"]


# --------------------------------------------------------------------------
# Modelo de simulacion
# --------------------------------------------------------------------------
def sample_traffic(rng: np.random.Generator, hour: int) -> str:
    probs = PEAK_TRAFFIC_PROBS if hour in PEAK_HOURS else OFFPEAK_TRAFFIC_PROBS
    return str(rng.choice(config.TRAFFIC_LEVELS, p=probs))


def travel_time(base_time_min: float, traffic: str, weather: str) -> float:
    return base_time_min * config.TRAFFIC_FACTOR[traffic] * config.WEATHER_FACTOR[weather]


def service_time(package_count: int, package_weight_kg: float) -> float:
    """Tiempo de estacionamiento y entrega en el domicilio del cliente."""
    return 2.0 + 1.5 * package_count + 0.10 * package_weight_kg


def working_days(start: str, n: int) -> list[date]:
    """Devuelve ``n`` fechas de lunes a sabado a partir de ``start``."""
    current = date.fromisoformat(start)
    days = []
    while len(days) < n:
        if current.weekday() != 6:  # se omite el domingo
            days.append(current)
        current += timedelta(days=1)
    return days


def generate_dataset(
    n_journeys: int = config.N_JOURNEYS,
    seed: int = config.RANDOM_SEED,
    graph: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Genera los datasets limpios de entregas y jornadas.

    Returns:
        (deliveries, journeys): dos ``DataFrame`` sin defectos inyectados.

    Raises:
        ValueError: si ``n_journeys`` no es un entero positivo.
    """
    if not isinstance(n_journeys, (int, np.integer)) or n_journeys <= 0:
        raise ValueError("n_journeys debe ser un entero positivo")

    rng = np.random.default_rng(seed)
    graph = graph if graph is not None else load_graph(config.CITY_GRAPH_PATH)
    legs = build_leg_table(graph)
    clients = client_ids(graph)
    cd = config.DISTRIBUTION_CENTER

    deliveries, journeys = [], []
    delivery_counter = 0

    for j_idx, day in enumerate(working_days(config.FIRST_JOURNEY_DATE, n_journeys), start=1):
        journey_id = f"J{j_idx:04d}"
        weather = "rain" if rng.random() < RAIN_PROBABILITY else "clear"
        n_stops = int(rng.integers(config.MIN_STOPS, config.MAX_STOPS + 1))
        # Orden de visita no optimizado: representa la planeacion manual historica.
        stops = list(rng.permutation(clients)[:n_stops])
        start_hour = float(rng.uniform(*config.START_HOUR_RANGE))
        clock = start_hour

        origin = cd
        total_packages, delivery_distance, delivery_time = 0, 0.0, 0.0
        for order, dest in enumerate(stops, start=1):
            leg = legs[(origin, dest)]
            hour = int(clock)
            traffic = sample_traffic(rng, hour)
            package_count = int(np.clip(1 + rng.poisson(0.8), 1, 5))
            weight = float(np.sum(rng.gamma(2.0, 1.2, size=package_count)))
            noise = float(rng.normal(0.0, 1.5))
            time_min = (
                travel_time(leg["base_time_min"], traffic, weather)
                + service_time(package_count, weight)
                + noise
            )
            time_min = round(max(time_min, 1.0), 2)

            delivery_counter += 1
            deliveries.append({
                "delivery_id": f"D{delivery_counter:05d}",
                "journey_id": journey_id,
                "journey_date": day.isoformat(),
                "day_of_week": day.weekday(),
                "stop_order": order,
                "origin_node": origin,
                "destination_node": dest,
                "distance_km": leg["distance_km"],
                "base_time_min": leg["base_time_min"],
                "hops": leg["hops"],
                "departure_hour": hour,
                "traffic_level": traffic,
                "weather": weather,
                "package_count": package_count,
                "package_weight_kg": round(weight, 2),
                "time_min": time_min,
                "is_synthetic": True,
            })
            total_packages += package_count
            delivery_distance += leg["distance_km"]
            delivery_time += time_min
            clock += time_min / 60.0
            origin = dest

        # Regreso al centro de distribucion (sin tiempo de servicio).
        back = legs[(origin, cd)]
        return_traffic = sample_traffic(rng, int(clock))
        return_time = round(max(
            travel_time(back["base_time_min"], return_traffic, weather)
            + float(rng.normal(0.0, 1.0)), 1.0), 2)
        clock += return_time / 60.0

        journeys.append({
            "journey_id": journey_id,
            "journey_date": day.isoformat(),
            "day_of_week": day.weekday(),
            "weather": weather,
            "start_hour": round(start_hour, 2),
            "n_stops": n_stops,
            "total_packages": total_packages,
            "delivery_distance_km": round(delivery_distance, 2),
            "return_distance_km": back["distance_km"],
            "total_distance_km": round(delivery_distance + back["distance_km"], 2),
            "delivery_time_min": round(delivery_time, 2),
            "return_time_min": return_time,
            "total_time_min": round(delivery_time + return_time, 2),
            "end_hour": round(clock, 2),
            "route": "-".join([cd, *stops, cd]),
            "is_synthetic": True,
        })

    return (
        pd.DataFrame(deliveries, columns=DELIVERY_COLUMNS),
        pd.DataFrame(journeys, columns=JOURNEY_COLUMNS),
    )


def inject_quality_issues(deliveries: pd.DataFrame, seed: int = config.RANDOM_SEED) -> pd.DataFrame:
    """Introduce defectos controlados para simular un registro historico real.

    - ``weather`` faltante en ~3 % de las filas.
    - ``package_weight_kg`` faltante en ~2 % de las filas.
    - 6 filas duplicadas exactas.
    """
    rng = np.random.default_rng(seed + 1)
    raw = deliveries.copy()
    n = len(raw)
    weather_idx = rng.choice(n, size=int(round(n * config.MISSING_RATE_WEATHER)), replace=False)
    weight_idx = rng.choice(n, size=int(round(n * config.MISSING_RATE_WEIGHT)), replace=False)
    raw.loc[weather_idx, "weather"] = np.nan
    raw.loc[weight_idx, "package_weight_kg"] = np.nan

    dup_idx = rng.choice(n, size=config.N_DUPLICATED_ROWS, replace=False)
    raw = pd.concat([raw, raw.loc[dup_idx]], ignore_index=True)
    return raw.sort_values(["delivery_id"], kind="stable").reset_index(drop=True)


def save_raw_datasets(
    n_journeys: int = config.N_JOURNEYS,
    seed: int = config.RANDOM_SEED,
    raw_dir: Path = config.RAW_DIR,
) -> dict[str, Path]:
    """Genera y guarda los CSV crudos. Devuelve las rutas escritas."""
    deliveries, journeys = generate_dataset(n_journeys=n_journeys, seed=seed)
    raw_deliveries = inject_quality_issues(deliveries, seed=seed)

    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    deliveries_path = raw_dir / config.RAW_DELIVERIES_PATH.name
    journeys_path = raw_dir / config.RAW_JOURNEYS_PATH.name
    raw_deliveries.to_csv(deliveries_path, index=False)
    journeys.to_csv(journeys_path, index=False)
    return {"deliveries": deliveries_path, "journeys": journeys_path}


if __name__ == "__main__":
    written = save_raw_datasets()
    for name, path in written.items():
        df = pd.read_csv(path)
        print(f"{name}: {len(df)} filas -> {path.relative_to(config.REPO_ROOT)}")
