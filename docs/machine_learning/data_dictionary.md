# Diccionario de datos — Módulo de Machine Learning

**Proyecto:** NovaRoute Logistics · **Responsable:** Ricardo Díaz Avila · **Versión:** 1.1 (30/11/2026)

**Contrato general:** `docs/data_contract.md` es el contrato de datos del equipo y su implementación está en
`backend/contracts/contracts.py`. Este diccionario detalla las secciones de *Entrega* y *Jornada* de ese contrato.

> **Todos los registros son sintéticos** (`is_synthetic = True`). Se generan con
> `backend/features/machine_learning/data_generator.py` usando la semilla fija `42`.
> No representan entregas, clientes ni personas reales.

## 1. Relación con los contratos del equipo

| Referencia | Uso en este módulo |
|---|---|
| `docs/data_contract.md` | Contrato general: Node, Edge, AlgorithmResult, Delivery, Journey y resultados de ML. |
| `backend/contracts/contracts.py` | `PredictionResult`, `ClusterResult`, `InvalidInputError` y `ModelNotFoundError`; `schemas.py` solo los reutiliza. |
| `backend/data/city_graph.json` | Nodos (`id`, `type`, `name`, `x`, `y`) y aristas (`from`, `to`, `distance_km`, `time_min`). Se respetan los nombres exactos. |
| `backend/models/algorithm_result.py` | Las salidas de ML siguen el mismo estilo: dataclass plana con `success` y `message`. |

### 1.1 Campos de tiempo (definición formal)

| Campo | Dónde aparece | Definición |
|---|---|---|
| `Edge.time_min` | `city_graph.json` | Tiempo **nominal** de una sola conexión del grafo, en minutos. |
| `base_time_min` | Dataset de entregas | Suma de `Edge.time_min` de las conexiones de la ruta de menor distancia entre `origin_node` y `destination_node`. Es una variable de entrada. |
| `time_min` | Dataset de entregas | Tiempo **observado** del tramo (sintético): `base_time_min` ajustado por tráfico y clima, más el tiempo de entrega y una variación aleatoria. Es la **variable objetivo** de KNN, Decision Tree y Random Forest. |

## 2. Archivos

| Archivo | Filas | Descripción |
|---|---|---|
| `backend/data/datasets/deliveries_raw.csv` | 1 678 | Entregas con defectos inyectados (faltantes y 6 duplicados). |
| `backend/data/datasets/journeys_raw.csv` | 300 | Resumen por jornada. |
| `backend/data/datasets/deliveries_processed.csv` | 1 672 | Entregas limpias (sin duplicados ni valores fuera de rango). Conserva faltantes para imputarlos en el pipeline. |
| `backend/data/datasets/journeys_processed.csv` | 300 | Jornadas validadas. |

## 3. Entregas (`deliveries_*.csv`) — una fila por tramo origen → cliente

| Campo | Tipo | Unidad / dominio | Rango válido | Descripción | Uso en ML |
|---|---|---|---|---|---|
| `delivery_id` | str | `D00001`… | único | Identificador de la entrega. | — |
| `journey_id` | str | `J0001`… | — | Jornada a la que pertenece. | Agrupación para la partición |
| `journey_date` | str (ISO 8601) | `YYYY-MM-DD` | lunes a sábado | Fecha de la jornada (desde 2026-01-05). | — |
| `day_of_week` | int | 0 = lunes … 5 = sábado | 0–5 | Día de la semana. | Numérica |
| `stop_order` | int | posición | 1–8 | Orden de la parada dentro de la jornada. | Numérica |
| `origin_node` | str | id de nodo | `CD`, `C1`–`C8` | Nodo de salida del tramo. | — |
| `destination_node` | str | id de nodo | `C1`–`C8` | Cliente que recibe la entrega. | — |
| `distance_km` | float | km | 0.1–60 | Distancia de la ruta más corta en el grafo. | Numérica |
| `base_time_min` | float | min | 1–120 | Suma de `time_min` de las aristas de esa ruta (tiempo nominal). | Numérica |
| `hops` | int | conexiones | 1–14 | Número de aristas recorridas. | Numérica |
| `departure_hour` | int | hora (0–23) | 6–23 | Hora de salida del tramo. | Numérica |
| `traffic_level` | str | `low`, `medium`, `high` | categorías | Nivel de tráfico al salir. | Categórica (one-hot) |
| `weather` | str | `clear`, `rain` | categorías; admite vacío | Clima de la jornada. | Categórica (imputación por moda) |
| `package_count` | int | paquetes | 1–5 | Paquetes entregados al cliente. | Numérica |
| `package_weight_kg` | float | kg | 0–60; admite vacío | Peso total de los paquetes. | Numérica (imputación por mediana) |
| `time_min` | float | min | 1–300 | **Objetivo.** Tiempo observado: traslado + entrega. | Variable objetivo |
| `is_synthetic` | bool | `True` | siempre `True` | Marca de dato sintético. | — |

## 4. Jornadas (`journeys_*.csv`) — una fila por día

| Campo | Tipo | Descripción |
|---|---|---|
| `journey_id`, `journey_date`, `day_of_week`, `weather` | — | Igual que en entregas. |
| `start_hour` | float | Hora decimal de salida del CD (8.0–10.0). |
| `n_stops` | int | Clientes visitados (3–8). |
| `total_packages` | int | Paquetes entregados en la jornada. |
| `delivery_distance_km` / `return_distance_km` / `total_distance_km` | float | Distancia de las entregas, del regreso al CD y total. |
| `delivery_time_min` / `return_time_min` / `total_time_min` | float | Tiempo de las entregas, del regreso y total. |
| `end_hour` | float | Hora decimal de llegada al CD. |
| `route` | str | Secuencia visitada, p. ej. `CD-C3-C1-C7-CD`. |
| `is_synthetic` | bool | Siempre `True`. |

Variables usadas en PCA y K-Means: `total_distance_km`, `total_time_min`, `n_stops`, `start_hour`, `total_packages`.

## 5. Reglas de generación

1. Se simulan 300 jornadas, una por día laborable, con un vehículo que sale del CD y regresa al CD.
2. Cada jornada visita entre 3 y 8 clientes distintos, en un **orden aleatorio no optimizado** (planeación manual histórica).
3. Para cada tramo se toma la ruta de menor distancia del grafo (Floyd-Warshall usado solo para preparar datos)
   y se calculan `distance_km`, `base_time_min` y `hops` con `backend/utils/path_metrics.py`.
4. Tráfico: en horas pico (8, 9, 13, 14, 18 y 19 h) las probabilidades bajo/medio/alto son 0.15/0.40/0.45;
   fuera de pico, 0.50/0.35/0.15. Lluvia: probabilidad 0.25 por jornada.
5. Paquetes: `1 + Poisson(0.8)`, limitado a 1–5. Peso: suma de `Gamma(2, 1.2)` por paquete.
6. Tiempo observado:

   `time_min = base_time_min × f_tráfico × f_clima + (2 + 1.5 × package_count + 0.10 × package_weight_kg) + ε`

   con `f_tráfico` = 1.00 / 1.25 / 1.60, `f_clima` = 1.00 (despejado) / 1.15 (lluvia) y `ε ~ Normal(0, 1.5)`.
7. Defectos inyectados en el archivo crudo: `weather` vacío en ≈3 % de las filas (51), `package_weight_kg` vacío en ≈2 % (33)
   y 6 filas duplicadas exactas.

**Limitación:** como el objetivo sigue una fórmula conocida con ruido pequeño, los modelos obtienen métricas altas.
Estas métricas validan la implementación, pero no deben presentarse como el desempeño esperado con datos reales.
