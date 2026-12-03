# Contrato de datos — NovaRoute Logistics

Contrato general del equipo. Define los nombres, tipos y estructuras que comparten los módulos.
La implementación en código está en `backend/contracts/contracts.py`.

**Regla:** cualquier cambio en campos o estructuras se aprueba entre los tres integrantes y se documenta aquí
(Plan de trabajo, sección 5).

| Sección | Responsable | Estado |
|---|---|---|
| 1. Grafo (Node, Edge) | Emilio | Implementado en `backend/data/city_graph.json` |
| 2. AlgorithmResult | Emilio | Implementado en `backend/models/algorithm_result.py` |
| 3. Entrega (Delivery) y 4. Jornada (Journey) | Ricardo | Implementado en `backend/data/datasets/` |
| 5. Resultados de Machine Learning | Ricardo | Implementado en `backend/contracts/contracts.py` |
| 6. Vehicle, GeneticResult y documentos de MongoDB | Emilio / Gustavo | Pendiente de definir por su responsable |

---

## 1. Grafo de la ciudad (`backend/data/city_graph.json`)

**Node** — 15 nodos: `CD` (centro de distribución), `I1`–`I6` (intersecciones) y `C1`–`C8` (clientes).

| Campo | Tipo | Descripción |
|---|---|---|
| `id` | str | Identificador único (`CD`, `I1`…`I6`, `C1`…`C8`) |
| `type` | str | `distribution_center`, `intersection` o `client` |
| `name` | str | Nombre legible |
| `x`, `y` | int | Coordenadas en el plano de la ciudad |

**Edge** — 24 conexiones no dirigidas (cada una se almacena una sola vez).

| Campo | Tipo | Descripción |
|---|---|---|
| `from`, `to` | str | Nodos que conecta |
| `distance_km` | float | Distancia de la conexión en kilómetros |
| `time_min` | float | **Tiempo nominal** de la conexión en minutos |

## 2. AlgorithmResult (`backend/models/algorithm_result.py`)

| Campo | Tipo | Descripción |
|---|---|---|
| `algorithm` | str | Nombre del algoritmo (por ejemplo `BFS`) |
| `start_node`, `goal_node` | str | Origen y destino |
| `cost_metric` | str | Métrica optimizada (por ejemplo `hops`) |
| `path` | list[str] | Ruta encontrada |
| `distance_km`, `time_min` | float | Distancia y tiempo nominal de la ruta |
| `explored_nodes` | int | Nodos explorados |
| `execution_ms` | float | Tiempo de ejecución |
| `success` | bool | Si se encontró ruta |
| `message` | str | Mensaje descriptivo |

## 3. Entrega (Delivery) — `deliveries_processed.csv`

Un registro por tramo origen → cliente dentro de una jornada. Detalle completo en
`docs/machine_learning/data_dictionary.md`.

Campos: `delivery_id`, `journey_id`, `journey_date`, `day_of_week`, `stop_order`, `origin_node`,
`destination_node`, `distance_km`, `base_time_min`, `hops`, `departure_hour`, `traffic_level`, `weather`,
`package_count`, `package_weight_kg`, `time_min`, `is_synthetic`.

## 4. Jornada (Journey) — `journeys_processed.csv`

Un registro por día de trabajo: salida del CD, visita de 3 a 8 clientes y regreso al CD.

Campos: `journey_id`, `journey_date`, `day_of_week`, `weather`, `start_hour`, `n_stops`, `total_packages`,
`delivery_distance_km`, `return_distance_km`, `total_distance_km`, `delivery_time_min`, `return_time_min`,
`total_time_min`, `end_hour`, `route`, `is_synthetic`.

## 5. Resultados de Machine Learning (`backend/contracts/contracts.py`)

| Estructura | Campos |
|---|---|
| `PredictionResult` | `model: str`, `predicted_time_min: float`, `input_features: dict`, `success: bool`, `message: str` |
| `ClusterResult` | `cluster: int`, `profile_name: str`, `pca_coordinates: list[float]` (PC1, PC2), `input_features: dict`, `success: bool`, `message: str` |
| `InvalidInputError` | Subclase de `ValueError`: la entrada no cumple el contrato |
| `ModelNotFoundError` | Subclase de `FileNotFoundError`: falta un modelo `.joblib` |

Ambas clases tienen `to_dict()` para mostrarse en Streamlit o guardarse en MongoDB. `PredictionResult` y
`ClusterResult` complementan los contratos compartidos sin modificar Node, Edge, AlgorithmResult ni los demás.

## 6. Significado de los campos de tiempo

| Campo | Dónde aparece | Significado |
|---|---|---|
| `Edge.time_min` | `city_graph.json` | Tiempo nominal de **una conexión** del grafo |
| `AlgorithmResult.time_min` | Resultados de búsqueda | Suma de `Edge.time_min` de la ruta encontrada |
| `base_time_min` | Dataset de entregas | Suma de `Edge.time_min` de la ruta más corta (en distancia) entre origen y destino |
| `time_min` | Dataset de entregas | **Tiempo observado** del tramo (sintético): traslado con tráfico y clima + entrega. Es la variable objetivo de los modelos |

## 7. Pendiente de definir

- `Vehicle` y `GeneticResult` (Emilio, Sprint 3 de búsqueda).
- Estructura de los documentos de MongoDB (Gustavo).
