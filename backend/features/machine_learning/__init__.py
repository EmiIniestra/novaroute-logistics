"""Módulo de Datos y Machine Learning de NovaRoute Logistics (Ricardo Díaz).

Submódulos:
- ``config``: rutas, semilla y variables.
- ``data_generator``: dataset sintético reproducible sobre city_graph.json.
- ``preprocessing``: validación, limpieza, preprocesador y partición por jornada.
- ``eda``: análisis exploratorio.
- ``knn``, ``decision_tree``, ``random_forest``: modelos supervisados (time_min).
- ``evaluation``: MAE, RMSE, R², tolerancia absoluta y gráficas.
- ``pca``, ``kmeans``: aprendizaje no supervisado sobre jornadas.
- ``pipeline``: flujo completo (datos, entrenamiento y análisis).
- ``inference``: API interna para Streamlit.
- ``schemas``: reexporta los contratos de ``backend/contracts/contracts.py``.
"""
