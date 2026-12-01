# Módulo de Datos y Machine Learning

Responsable: Ricardo Díaz
Rama: ricardo-diaz

Este módulo genera y prepara datos sintéticos de entregas, entrena modelos de regresión para predecir
`time_min`, aplica PCA y K-Means a jornadas, y proporciona una API de inferencia estable para la aplicación
Streamlit. Los datos no representan personas, clientes ni operaciones reales.

---

## 1. Responsable

| Dato | Valor |
|---|---|
| Responsable | Ricardo Díaz Avila (222411209) |
| Rama | `ricardo-diaz` → Pull Request hacia `develop` |
| Integración | Gustavo Ovando (Streamlit) consume `inference.py`; Emilio Iniestra aporta el grafo |

## 2. Propósito

1. **Predecir `time_min`**: el tiempo de un tramo de entrega (traslado + entrega), con KNN, Decision Tree y Random Forest.
2. **Segmentar jornadas**: encontrar tipos de jornada con PCA y K-Means.
3. **Practicar procesamiento distribuido** con una demostración limitada de PySpark.

## 3. Estructura

```
backend/
├── contracts/contracts.py              # PredictionResult, ClusterResult, InvalidInputError, ModelNotFoundError
├── data/
│   ├── city_graph.json                 # grafo oficial (Emilio), solo lectura
│   ├── datasets/                       # deliveries_raw/processed.csv, journeys_raw/processed.csv
│   └── ml_models/                      # *_pipeline.joblib + metadatos .json
├── features/
│   ├── machine_learning/
│   │   ├── config.py                   # rutas, semilla 42, variables y parámetros
│   │   ├── data_generator.py           # dataset sintético reproducible
│   │   ├── preprocessing.py            # validación, limpieza, preprocesador, partición por jornada
│   │   ├── eda.py                      # análisis exploratorio y gráficas
│   │   ├── knn.py                      # KNN Regressor
│   │   ├── decision_tree.py            # Decision Tree Regressor y curva de profundidad
│   │   ├── random_forest.py            # Random Forest Regressor
│   │   ├── evaluation.py               # MAE, RMSE, R², tolerancia absoluta y gráficas
│   │   ├── pca.py                      # PCA sobre jornadas
│   │   ├── kmeans.py                   # K-Means: selección de K y perfiles
│   │   ├── pipeline.py                 # flujo completo: datos, entrenamiento, PCA y K-Means
│   │   ├── inference.py                # API interna para Streamlit
│   │   └── schemas.py                  # reexporta los contratos de backend/contracts
│   └── spark/processing.py             # demostración PySpark
└── tests/machine_learning/             # pruebas del módulo
notebooks/01_exploratory_analysis.ipynb # análisis exploratorio y modelos
docs/
├── data_contract.md                    # contrato general del equipo
└── machine_learning/                   # este README, diccionario, figures/ y results/
```

Los manuales (manual técnico y guía de integración) no se versionan en el repositorio; se entregan aparte
junto con la documentación del proyecto.

## 4. Dataset

| Archivo (`backend/data/datasets/`) | Registros | Descripción |
|---|---|---|
| `deliveries_raw.csv` | 1 678 | Entregas con defectos inyectados: 51 `weather` vacíos, 33 `package_weight_kg` vacíos, 6 duplicados |
| `deliveries_processed.csv` | 1 672 | Entregas limpias (sin duplicados ni valores fuera de rango) |
| `journeys_raw.csv` | 300 | Resumen por jornada |
| `journeys_processed.csv` | 300 | Jornadas validadas |

Datos **sintéticos** generados con `seed = 42` sobre `city_graph.json`: 300 jornadas (una por día de lunes a
sábado desde el 05/01/2026), cada una con 3 a 8 clientes. Todos los registros tienen `is_synthetic = True`.
Detalle de campos en [`data_dictionary.md`](data_dictionary.md).

## 5. Variable objetivo

`time_min`: tiempo **observado** (sintético) de un tramo, en minutos. No es el `time_min` del grafo:

| Campo | Significado |
|---|---|
| `Edge.time_min` | Tiempo nominal de una conexión del grafo |
| `base_time_min` | Suma de `Edge.time_min` de la ruta más corta (variable de entrada) |
| `time_min` | `base_time_min × f_tráfico × f_clima + tiempo de entrega + ruido` (objetivo) |

## 6. Variables de entrada

| Variable | Tipo | Rango válido | Tratamiento |
|---|---|---|---|
| `distance_km` | float | 0.1–60 | numérica |
| `base_time_min` | float | 1–120 | numérica |
| `hops` | int | 1–14 | numérica |
| `departure_hour` | int | 6–23 | numérica |
| `day_of_week` | int | 0–5 (lunes–sábado) | numérica |
| `stop_order` | int | 1–8 | numérica |
| `package_count` | int | 1–5 | numérica |
| `package_weight_kg` | float o vacío | 0–60 | numérica, imputación por mediana |
| `traffic_level` | str | `low`, `medium`, `high` | one-hot |
| `weather` | str o vacío | `clear`, `rain` | one-hot, imputación por moda |

## 7. Preparación

- **Limpieza determinista** (`preprocessing.clean_deliveries`): elimina duplicados, convierte tipos y descarta valores fuera de rango.
- **Dentro del Pipeline** (sin fuga de información): imputación (mediana / moda), codificación one-hot y escalado `StandardScaler` (solo KNN).
- **Partición por jornada** (`journey_id`): 80 % entrenamiento (1 354 entregas, 240 jornadas) y 20 % prueba (318 entregas, 60 jornadas). Las entregas de una misma jornada nunca se reparten entre ambos conjuntos.
- **Validación cruzada**: `GroupKFold(5)` por jornada dentro de `GridSearchCV`.

## 8. Supervisado

| Modelo | Archivo | Rejilla evaluada | Parámetros elegidos |
|---|---|---|---|
| KNN Regressor | `knn.py` | `n_neighbors` 3–21; `weights` uniform/distance | `n_neighbors=5`, `weights=distance` |
| Decision Tree Regressor | `decision_tree.py` | `max_depth` 3–10/None; `min_samples_leaf` 1–20 | `max_depth=10`, `min_samples_leaf=5` |
| Random Forest Regressor | `random_forest.py` | 300 árboles; `max_depth` None/8/12; `min_samples_leaf` 1/3/5; `max_features` 1.0/0.5 | `max_depth=12`, `max_features=0.5`, `min_samples_leaf=1` |

## 9. Métricas

- **MAE**: error absoluto medio, en minutos.
- **RMSE**: raíz del error cuadrático medio, en minutos (penaliza más los errores grandes).
- **R²**: proporción de la varianza de `time_min` explicada.
- **Tolerancia absoluta**: proporción de predicciones con error ≤ 1, 2 y 5 minutos. *No* es una accuracy de
  clasificación; Accuracy, Precision, Recall y F1 no aplican porque los modelos son de regresión.

## 10. Resultados

Conjunto de prueba (318 entregas). Fuente: `docs/machine_learning/results/supervised_metrics.json`.

| Modelo | MAE | RMSE | R² | RMSE validación cruzada | Error ≤ 2 min | Error ≤ 5 min |
|---|---|---|---|---|---|---|
| **Random Forest** | **1.466** | **1.864** | **0.960** | 1.901 ± 0.142 | 73.0 % | 99.7 % |
| Decision Tree | 1.793 | 2.308 | 0.939 | 2.279 ± 0.174 | 60.1 % | 96.9 % |
| KNN | 2.240 | 2.899 | 0.904 | 3.091 ± 0.274 | 54.7 % | 92.5 % |
| Línea base (media) | 7.482 | 9.379 | −0.003 | — | — | — |

## 11. Modelo elegido

**Random Forest** (modelo predeterminado de la API). Tiene el menor MAE y RMSE en prueba, el menor RMSE de
validación cruzada y la menor variación entre particiones. Su RMSE (1.86 min) es cercano al ruido de la
simulación (1.5 min). No se eligió solo por R²: el orden es el mismo con todas las métricas.

## 12. No supervisado

Sobre las 300 jornadas, con 5 variables estandarizadas: `total_distance_km`, `total_time_min`, `n_stops`,
`start_hour`, `total_packages`.

- **PCA** (`pca.py`): PC1 = 70.62 % (tamaño de la jornada) y PC2 = 20.10 % (hora de inicio). Las dos primeras
  componentes explican conjuntamente el **90.72 % de la varianza total** y se usan para la visualización bidimensional.
- **K-Means** (`kmeans.py`): se evaluó K = 2…10; regla: mayor coeficiente de silueta con K ≤ 6.
  **K = 2**, silueta **0.424** (separación moderada).

| Cluster | Jornadas | Distancia (km) | Duración (min) | Paradas | Paquetes |
|---|---|---|---|---|---|
| Jornadas largas | 154 | 87.62 | 221.09 | 6.99 | 13.01 |
| Jornadas cortas | 146 | 54.41 | 140.80 | 4.08 | 7.09 |

## 13. PySpark

`backend/features/spark/processing.py`, demostración limitada con Spark 3.5.5 en modo `local[2]`:

1. **Lectura** de `deliveries_raw.csv` con esquema explícito (1 678 filas).
2. **Limpieza**: `dropDuplicates()` (quedan 1 672), `weather` vacío → `unknown`, peso vacío → mediana.
3. **Transformación**: `speed_kmh`, `delay_min`, `is_peak_hour`.
4. **Agregación** por tráfico, clima, cliente y las 5 jornadas más largas (`docs/machine_learning/results/pyspark_*`).

Los resultados coinciden con pandas (verificado en pruebas). En Windows sin `winutils.exe` Spark no escribe
archivos; por eso los resultados se guardan con pandas.

## 14. Artefactos

| Archivo (`backend/data/ml_models/`) | Tamaño | Contenido |
|---|---|---|
| `knn_pipeline.joblib` | 53 KB | Preprocesamiento + KNN |
| `decision_tree_pipeline.joblib` | 11 KB | Preprocesamiento + árbol |
| `random_forest_pipeline.joblib` | 6.6 MB | Preprocesamiento + bosque (comprimido con `compress=3`) |
| `pca_pipeline.joblib` | 1.4 KB | StandardScaler + PCA |
| `kmeans_pipeline.joblib` | 1.2 KB | StandardScaler + K-Means |
| `models_metadata.json` / `unsupervised_metadata.json` | — | Métricas, parámetros, variables y hash del dataset |

Se versiona un único conjunto final. Para regenerarlo: `python -m backend.features.machine_learning.pipeline`
(con la semilla 42 los modelos salen idénticos byte por byte).

## 15. Inferencia

`backend/features/machine_learning/inference.py`. La interfaz no necesita importar modelos, scalers ni encoders.

| Función | Devuelve | Excepciones |
|---|---|---|
| `list_available_models()` | `list[str]` | — |
| `load_model(name)` | Pipeline entrenado (`knn`, `decision_tree`, `random_forest`, `pca`, `kmeans`) | `InvalidInputError`, `ModelNotFoundError` |
| `build_delivery_features(origin, destination, departure_hour, day_of_week, traffic_level, weather, package_count, package_weight_kg, stop_order=1)` | `dict` validado | `InvalidInputError` |
| `validate_delivery_input(record)` | `dict` normalizado | `InvalidInputError` |
| `predict_time(record, model_name="random_forest")` | `PredictionResult` | `InvalidInputError`, `ModelNotFoundError` |
| `predict_batch(records, model_name)` | `list[PredictionResult]` | ídem |
| `predict_all_models(record)` | `dict[str, PredictionResult]` (KNN, árbol y bosque) | ídem |
| `evaluate_model(model_name)` | `dict` con `mae`, `rmse`, `r2`, `n_test` | `InvalidInputError` |
| `get_model_metrics()` | `dict` (métricas persistidas, serializable) | `ModelNotFoundError` |
| `get_metrics_table()` | `pandas.DataFrame` para Streamlit | `ModelNotFoundError` |
| `get_clustering_results()` | `dict` con PCA, K y perfiles | `ModelNotFoundError` |
| `assign_journey_cluster(journey)` | `ClusterResult` | `InvalidInputError` |

Contratos devueltos (`backend/contracts/contracts.py`):

```python
PredictionResult(model, predicted_time_min, input_features, success=True, message="Prediction completed")
ClusterResult(cluster, profile_name, pca_coordinates, input_features, success=True, message="Cluster assigned")
```

## 16. Ejemplos

```python
from backend.features.machine_learning.inference import (
    assign_journey_cluster, build_delivery_features, predict_time)

record = build_delivery_features(
    origin="CD", destination="C3", departure_hour=9, day_of_week=0,
    traffic_level="medium", weather="clear", package_count=2, package_weight_kg=4.5)
result = predict_time(record, model_name="random_forest")
assert result.success
print(result.predicted_time_min)          # ≈ 39.7 min (valor esperado por la simulación: 39.2)

cluster = assign_journey_cluster({"total_distance_km": 90, "total_time_min": 230,
                                  "n_stops": 7, "start_hour": 9, "total_packages": 13})
print(cluster.profile_name, cluster.pca_coordinates)   # Jornadas largas [PC1, PC2]
```

## 17. Pruebas

```bash
python -m py_compile backend/contracts/contracts.py
python -m pytest backend/tests/machine_learning -q     # 73 pruebas ML
python -m pytest backend/tests -q                      # 79 en total (73 ML + 6 búsqueda)
```

Resultado real (30/11/2026): **79 aprobadas, 0 fallidas, 0 omitidas** (`docs/machine_learning/results/test_summary.json`).
Cada componente tiene caso correcto, caso límite y caso de error; incluye pruebas de `traffic_level="jam"` →
`InvalidInputError`, modelo inexistente → `ModelNotFoundError`, PCA con dos coordenadas, reproducibilidad con
`seed = 42` y que `city_graph.json` no fue modificado. Sin Java, las 4 pruebas de PySpark se omiten.

## 18. Instalación

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
java -version                      # PySpark 3.5 requiere Java 8, 11 o 17 (probado con Java 8)
```

## 19. Ejecución

```bash
python -m backend.features.machine_learning.pipeline   # datos, modelos, PCA y K-Means (~1 min)
python -m backend.features.machine_learning.eda        # gráficas del análisis exploratorio
python -m backend.features.spark.processing            # demostración PySpark
python -m pytest backend/tests -q                      # pruebas
```

Ejecutar siempre desde la raíz del repositorio. El pipeline reescribe `docs/machine_learning/results/` y los
metadatos; no hacer commit de esos cambios si solo se está verificando (`git restore .`).

## 20. Streamlit

```python
import streamlit as st
from backend.features.machine_learning import inference
from backend.features.machine_learning.schemas import InvalidInputError, ModelNotFoundError

try:
    record = inference.build_delivery_features(origin, destination, departure_hour=hour, day_of_week=day,
                                               traffic_level=traffic, weather=weather,
                                               package_count=packages, package_weight_kg=weight)
    for name, res in inference.predict_all_models(record).items():
        st.metric(name, f"{res.predicted_time_min} min")
    st.dataframe(inference.get_metrics_table())
except InvalidInputError as exc:
    st.error(str(exc))
except ModelNotFoundError:
    st.warning("Faltan los modelos: python -m backend.features.machine_learning.pipeline")
```

- Para MongoDB, guardar `resultado.to_dict()`.
- Los modelos se cargan una sola vez (caché interna de `load_model`).
- Las gráficas para `st.image` están en `docs/machine_learning/figures/`.

## 21. Limitaciones

- Datos **sintéticos**: `time_min` sigue una regla conocida con poco ruido, por eso las métricas son altas; no
  representan el desempeño con datos reales.
- Los factores de tráfico, lluvia y tiempo de entrega son supuestos de la simulación, no mediciones.
- Con 8 clientes y 15 nodos hay pocas rutas distintas.
- K-Means muestra una separación moderada (silueta 0.424): las jornadas forman un continuo.
- PySpark no aporta rendimiento con este volumen y requiere Java.
- Alcance académico: un vehículo, una ciudad simulada y una jornada por día.
