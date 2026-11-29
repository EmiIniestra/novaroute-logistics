"""Entrenamiento y comparacion de los modelos supervisados.

Los tres modelos predicen exactamente la misma variable: ``time_min``
(tiempo observado de un tramo de entrega, en minutos).

Procedimiento:
1. Se separan jornadas completas: 80 % entrenamiento y 20 % prueba.
2. En el entrenamiento se buscan hiperparametros con ``GridSearchCV`` y
   validacion cruzada agrupada por jornada (``GroupKFold``, 5 particiones).
3. El mejor pipeline se reentrena con todo el entrenamiento y se evalua una
   sola vez en prueba (MAE, RMSE, R2).
4. Se guardan los pipelines con joblib junto con un archivo de metadatos.

Uso::

    python -m backend.features.machine_learning.train_models
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from backend.features.machine_learning import config, evaluation
from backend.features.machine_learning.preprocessing import (
    build_preprocessor,
    load_csv,
    train_test_split_by_journey,
)

SUPERVISED_MODELS = ("knn", "decision_tree", "random_forest")
METADATA_FILE = "models_metadata.json"


def model_specs(seed: int = config.RANDOM_SEED) -> dict[str, tuple[Pipeline, dict]]:
    """Define cada pipeline y su rejilla de hiperparametros."""
    return {
        "knn": (
            Pipeline([("preprocess", build_preprocessor(scale_numeric=True)),
                      ("model", KNeighborsRegressor())]),
            {"model__n_neighbors": [3, 5, 7, 9, 11, 15, 21],
             "model__weights": ["uniform", "distance"]},
        ),
        "decision_tree": (
            Pipeline([("preprocess", build_preprocessor(scale_numeric=False)),
                      ("model", DecisionTreeRegressor(random_state=seed))]),
            {"model__max_depth": [3, 4, 5, 6, 8, 10, None],
             "model__min_samples_leaf": [1, 5, 10, 20]},
        ),
        "random_forest": (
            Pipeline([("preprocess", build_preprocessor(scale_numeric=False)),
                      ("model", RandomForestRegressor(n_estimators=300, random_state=seed,
                                                      n_jobs=-1))]),
            {"model__max_depth": [None, 8, 12],
             "model__min_samples_leaf": [1, 3, 5],
             "model__max_features": [1.0, 0.5]},
        ),
    }


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def feature_importances(pipeline: Pipeline) -> pd.Series:
    """Importancias del arbol o bosque con nombres de columnas legibles."""
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    names = [n.split("__", 1)[1] for n in names]
    return pd.Series(pipeline.named_steps["model"].feature_importances_, index=names)


def depth_curve(X, y, groups, seed: int = config.RANDOM_SEED):
    """RMSE de entrenamiento vs validacion cruzada para varias profundidades."""
    depths = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20]
    train_rmse, cv_rmse = [], []
    for d in depths:
        pipe = Pipeline([("preprocess", build_preprocessor(scale_numeric=False)),
                         ("model", DecisionTreeRegressor(max_depth=d, random_state=seed))])
        res = cross_validate(pipe, X, y, groups=groups, cv=GroupKFold(config.CV_FOLDS),
                             scoring="neg_root_mean_squared_error", return_train_score=True)
        train_rmse.append(float(-res["train_score"].mean()))
        cv_rmse.append(float(-res["test_score"].mean()))
    return depths, train_rmse, cv_rmse


def train_all(
    data_path: Path = config.PROCESSED_DELIVERIES_PATH,
    models_dir: Path = config.MODELS_DIR,
    reports_dir: Path = config.REPORTS_DIR,
    figures_dir: Path = config.FIGURES_DIR,
    save: bool = True,
    seed: int = config.RANDOM_SEED,
) -> dict:
    """Entrena, evalua y (opcionalmente) guarda los tres modelos.

    Returns:
        Diccionario ``{modelo: {best_params, cv_rmse_mean, cv_rmse_std,
        train, test}}`` mas la clave ``baseline_mean``.
    """
    df = load_csv(data_path)
    X_train, X_test, y_train, y_test, groups = train_test_split_by_journey(df, seed=seed)
    cv = GroupKFold(n_splits=config.CV_FOLDS)

    results, fitted, predictions = {}, {}, {}
    for name, (pipeline, grid) in model_specs(seed).items():
        search = GridSearchCV(pipeline, grid, cv=cv, scoring="neg_root_mean_squared_error",
                              n_jobs=-1, refit=True)
        search.fit(X_train, y_train, groups=groups)
        best = search.best_estimator_
        idx = search.best_index_
        pred_test = best.predict(X_test)
        predictions[name] = pred_test
        fitted[name] = best
        results[name] = {
            "best_params": {k.replace("model__", ""): v for k, v in search.best_params_.items()},
            "cv_rmse_mean": float(-search.cv_results_["mean_test_score"][idx]),
            "cv_rmse_std": float(search.cv_results_["std_test_score"][idx]),
            "train": evaluation.regression_metrics(y_train, best.predict(X_train)),
            "test": evaluation.regression_metrics(y_test, pred_test),
        }

    baseline = DummyRegressor(strategy="mean").fit(X_train, y_train)
    predictions["baseline_mean"] = baseline.predict(X_test)
    results["baseline_mean"] = {
        "best_params": {"strategy": "mean"},
        "train": evaluation.regression_metrics(y_train, baseline.predict(X_train)),
        "test": evaluation.regression_metrics(y_test, predictions["baseline_mean"]),
    }

    table = evaluation.metrics_table(results)
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "target": config.TARGET,
        "numeric_features": config.NUMERIC_FEATURES,
        "categorical_features": config.CATEGORICAL_FEATURES,
        "random_seed": seed,
        "sklearn_version": sklearn.__version__,
        "dataset": str(Path(data_path).relative_to(config.REPO_ROOT)).replace("\\", "/")
        if Path(data_path).is_relative_to(config.REPO_ROOT) else str(data_path),
        "dataset_sha256": file_sha256(data_path),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_train_journeys": int(len(np.unique(groups))),
        "split": "train_test_split por jornada (80/20) + GroupKFold(5) en entrenamiento",
        "best_model": table.iloc[0]["model"],
        "results": results,
    }

    if save:
        models_dir, reports_dir, figures_dir = Path(models_dir), Path(reports_dir), Path(figures_dir)
        models_dir.mkdir(parents=True, exist_ok=True)
        reports_dir.mkdir(parents=True, exist_ok=True)
        for name, model in fitted.items():
            # compress=3 reduce el Random Forest de ~28 MB a unos pocos MB.
            joblib.dump(model, models_dir / f"{name}.joblib", compress=3)
        (models_dir / METADATA_FILE).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (reports_dir / "supervised_metrics.json").write_text(json.dumps(summary, indent=2),
                                                             encoding="utf-8")
        table.round(4).to_csv(reports_dir / "supervised_metrics.csv", index=False)

        evaluation.plot_metric_comparison(table, figures_dir / "sup_metric_comparison.png")
        evaluation.plot_predictions(y_test, predictions, figures_dir / "sup_pred_vs_real.png")
        evaluation.plot_residuals(y_test, predictions, figures_dir / "sup_residuals.png")
        evaluation.plot_feature_importance(
            feature_importances(fitted["random_forest"]),
            "Random Forest: importancia de variables", figures_dir / "sup_rf_importance.png")
        evaluation.plot_feature_importance(
            feature_importances(fitted["decision_tree"]),
            "Decision Tree: importancia de variables", figures_dir / "sup_dt_importance.png")
        depths, tr, cvs = depth_curve(X_train, y_train, groups, seed)
        evaluation.plot_depth_curve(depths, tr, cvs, figures_dir / "sup_dt_depth_curve.png")
        summary["decision_tree_depth_curve"] = {"depths": depths, "train_rmse": tr, "cv_rmse": cvs}
        (reports_dir / "supervised_metrics.json").write_text(json.dumps(summary, indent=2),
                                                             encoding="utf-8")

    summary["table"] = table
    return summary


if __name__ == "__main__":
    out = train_all()
    print(out["table"].round(3).to_string(index=False))
    print("Mejor modelo por RMSE de prueba:", out["best_model"])
