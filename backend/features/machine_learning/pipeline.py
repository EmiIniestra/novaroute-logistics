"""Flujo completo y reproducible del módulo de Datos y Machine Learning.

1. Genera los CSV crudos (semilla fija 42).
2. Limpia y genera los CSV procesados.
3. Entrena y evalúa KNN, Decision Tree y Random Forest (predicen ``time_min``).
4. Ejecuta PCA y K-Means sobre jornadas.

Los modelos se guardan en ``backend/data/ml_models/<nombre>_pipeline.joblib`` y
los resultados en ``docs/machine_learning/results/``.

Uso (desde la raíz del repositorio)::

    python -m backend.features.machine_learning.pipeline
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import GridSearchCV, GroupKFold

from backend.features.machine_learning import (
    config,
    data_generator,
    decision_tree,
    evaluation,
    kmeans,
    knn,
    pca,
    preprocessing,
    random_forest,
)
from backend.features.machine_learning.preprocessing import load_csv, train_test_split_by_journey

SUPERVISED_MODELS = (knn.NAME, decision_tree.NAME, random_forest.NAME)
METADATA_FILE = "models_metadata.json"
UNSUPERVISED_METADATA_FILE = "unsupervised_metadata.json"


def model_specs(seed: int = config.RANDOM_SEED) -> dict:
    """Pipeline sin entrenar y rejilla de hiperparámetros de cada modelo supervisado."""
    return {
        knn.NAME: (knn.build_pipeline(), knn.PARAM_GRID),
        decision_tree.NAME: (decision_tree.build_pipeline(seed), decision_tree.PARAM_GRID),
        random_forest.NAME: (random_forest.build_pipeline(seed), random_forest.PARAM_GRID),
    }


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _relative(path: Path) -> str:
    path = Path(path)
    if path.is_relative_to(config.REPO_ROOT):
        return str(path.relative_to(config.REPO_ROOT)).replace("\\", "/")
    return str(path)


# --------------------------------------------------------------------------
# Aprendizaje supervisado
# --------------------------------------------------------------------------
def train_supervised(
    data_path: Path = config.PROCESSED_DELIVERIES_PATH,
    models_dir: Path = config.MODELS_DIR,
    reports_dir: Path = config.REPORTS_DIR,
    figures_dir: Path = config.FIGURES_DIR,
    save: bool = True,
    seed: int = config.RANDOM_SEED,
) -> dict:
    """Entrena, evalúa y (opcionalmente) guarda los tres modelos supervisados.

    Partición 80/20 por jornada; hiperparámetros con GridSearchCV + GroupKFold(5).
    """
    df = load_csv(data_path)
    X_train, X_test, y_train, y_test, groups = train_test_split_by_journey(df, seed=seed)
    cv = GroupKFold(n_splits=config.CV_FOLDS)

    results, fitted, predictions = {}, {}, {}
    for name, (pipe, grid) in model_specs(seed).items():
        search = GridSearchCV(pipe, grid, cv=cv, scoring="neg_root_mean_squared_error",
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
            "test_tolerance": evaluation.tolerance_metrics(y_test, pred_test),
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
        "dataset": _relative(data_path),
        "dataset_sha256": file_sha256(data_path),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_train_journeys": int(len(np.unique(groups))),
        "split": "train_test_split por jornada (80/20) + GroupKFold(5) en entrenamiento",
        "model_files": {name: config.model_path(name, models_dir).name for name in SUPERVISED_MODELS},
        "best_model": table.iloc[0]["model"],
        "results": results,
    }

    if save:
        models_dir, reports_dir, figures_dir = Path(models_dir), Path(reports_dir), Path(figures_dir)
        models_dir.mkdir(parents=True, exist_ok=True)
        reports_dir.mkdir(parents=True, exist_ok=True)
        for name, model in fitted.items():
            # compress=3 reduce el Random Forest de ~28 MB a unos 6.5 MB.
            joblib.dump(model, config.model_path(name, models_dir), compress=3)

        evaluation.plot_metric_comparison(table, figures_dir / "sup_metric_comparison.png")
        evaluation.plot_predictions(y_test, predictions, figures_dir / "sup_pred_vs_real.png")
        evaluation.plot_residuals(y_test, predictions, figures_dir / "sup_residuals.png")
        evaluation.plot_feature_importance(
            evaluation.feature_importances(fitted[random_forest.NAME]),
            "Random Forest: importancia de variables", figures_dir / "sup_rf_importance.png")
        evaluation.plot_feature_importance(
            evaluation.feature_importances(fitted[decision_tree.NAME]),
            "Decision Tree: importancia de variables", figures_dir / "sup_dt_importance.png")
        depths, tr, cvs = decision_tree.depth_curve(X_train, y_train, groups, seed)
        evaluation.plot_depth_curve(depths, tr, cvs, figures_dir / "sup_dt_depth_curve.png")
        summary["decision_tree_depth_curve"] = {"depths": depths, "train_rmse": tr, "cv_rmse": cvs}

        text = json.dumps(summary, indent=2)
        (models_dir / METADATA_FILE).write_text(text, encoding="utf-8")
        (reports_dir / "supervised_metrics.json").write_text(text, encoding="utf-8")
        table.round(4).to_csv(reports_dir / "supervised_metrics.csv", index=False)

    summary["table"] = table
    return summary


# Nombre anterior, conservado por compatibilidad.
train_all = train_supervised


# --------------------------------------------------------------------------
# Aprendizaje no supervisado
# --------------------------------------------------------------------------
def run_unsupervised(
    data_path: Path = config.PROCESSED_JOURNEYS_PATH,
    models_dir: Path = config.MODELS_DIR,
    reports_dir: Path = config.REPORTS_DIR,
    figures_dir: Path = config.FIGURES_DIR,
    save: bool = True,
    seed: int = config.RANDOM_SEED,
) -> dict:
    """PCA y K-Means sobre jornadas; guarda pipelines, resultados y gráficas."""
    journeys = load_csv(data_path)
    X = preprocessing.journey_matrix(journeys)

    pca_res = pca.run_pca(X, seed)
    k_table = kmeans.evaluate_k(X, seed=seed)
    k = kmeans.choose_k(k_table)
    km_pipe = kmeans.fit_kmeans(X, k, seed)
    labels = km_pipe.named_steps["kmeans"].labels_
    profiles = kmeans.cluster_profiles(X, labels)

    summary = {
        "n_journeys": int(len(X)),
        "features": config.CLUSTER_FEATURES,
        "model_files": {pca.NAME: config.model_path(pca.NAME, models_dir).name,
                        kmeans.NAME: config.model_path(kmeans.NAME, models_dir).name},
        "pca": {
            "explained_variance_ratio": pca_res["explained_variance_ratio"],
            "cumulative_variance": pca_res["cumulative_variance"],
            "components_for_80pct": pca_res["components_for_80pct"],
            "loadings": pca_res["loadings"].round(4).to_dict(),
        },
        "kmeans": {
            "k_evaluation": k_table.round(4).to_dict(orient="records"),
            "chosen_k": k,
            "selection_rule": f"maximo coeficiente de silueta con K entre 2 y {kmeans.MAX_K_CHOSEN}",
            "silhouette": float(k_table.loc[k_table["k"] == k, "silhouette"].iloc[0]),
            "profiles": profiles.reset_index().to_dict(orient="records"),
        },
    }

    if save:
        models_dir, reports_dir, figures_dir = Path(models_dir), Path(reports_dir), Path(figures_dir)
        models_dir.mkdir(parents=True, exist_ok=True)
        reports_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(pca_res["pipeline"], config.model_path(pca.NAME, models_dir), compress=3)
        joblib.dump(km_pipe, config.model_path(kmeans.NAME, models_dir), compress=3)
        text = json.dumps(summary, indent=2)
        (models_dir / UNSUPERVISED_METADATA_FILE).write_text(text, encoding="utf-8")
        (reports_dir / "unsupervised_results.json").write_text(text, encoding="utf-8")
        profiles.to_csv(reports_dir / "kmeans_profiles.csv")
        journeys.assign(cluster=labels, pc1=pca_res["scores"][:, 0],
                        pc2=pca_res["scores"][:, 1]).to_csv(
            reports_dir / "journeys_with_clusters.csv", index=False)
        pca.plot_pca_variance(pca_res["explained_variance_ratio"], figures_dir / "pca_variance.png")
        pca.plot_loadings(pca_res["loadings"], figures_dir / "pca_loadings.png")
        kmeans.plot_elbow(k_table, k, figures_dir / "kmeans_elbow_silhouette.png")
        kmeans.plot_clusters_pca(pca_res["scores"], labels, profiles,
                                 figures_dir / "kmeans_clusters_pca.png")

    summary["profiles_table"] = profiles
    summary["k_table"] = k_table
    return summary


# --------------------------------------------------------------------------
# Flujo completo
# --------------------------------------------------------------------------
def run_all() -> dict:
    raw = data_generator.save_raw_datasets()
    processed = preprocessing.build_processed_datasets()
    supervised = train_supervised()
    unsupervised = run_unsupervised()
    return {"raw": raw, "processed": processed, "supervised": supervised,
            "unsupervised": unsupervised}


if __name__ == "__main__":
    out = run_all()
    print(out["supervised"]["table"].round(3).to_string(index=False))
    print("Mejor modelo por RMSE de prueba:", out["supervised"]["best_model"])
    var = out["unsupervised"]["pca"]["cumulative_variance"][1]
    print(f"PCA: PC1+PC2 = {var:.2%} de la varianza total")
    print("K elegido:", out["unsupervised"]["kmeans"]["chosen_k"])
