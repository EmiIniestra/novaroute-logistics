"""Metricas y graficas de evaluacion de los modelos de regresion."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # backend sin ventana: funciona en servidores y pruebas
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from backend.features.machine_learning import config

MODEL_LABELS = {
    "knn": "KNN Regressor",
    "decision_tree": "Decision Tree Regressor",
    "random_forest": "Random Forest Regressor",
    "baseline_mean": "Linea base (media)",
}
COLORS = {"knn": "#2E86C1", "decision_tree": "#E67E22", "random_forest": "#27AE60",
          "baseline_mean": "#95A5A6"}
NAVY = "#1B3A5C"


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """Calcula MAE, RMSE y R2.

    Raises:
        ValueError: si las longitudes difieren o no hay observaciones.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true y y_pred deben tener la misma longitud")
    if y_true.size == 0:
        raise ValueError("No hay observaciones para evaluar")
    if np.isnan(y_pred).any():
        raise ValueError("Las predicciones contienen NaN")
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def tolerance_metrics(y_true, y_pred, thresholds=config.TOLERANCES_MIN) -> dict[str, float]:
    """Proporción de predicciones con error absoluto <= t minutos (tolerancia absoluta).

    No es una «accuracy» de clasificación: los modelos son de regresión.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("y_true y y_pred deben tener la misma longitud y no estar vacíos")
    err = np.abs(y_true - y_pred)
    out = {f"within_{t}_min": float((err <= t).mean()) for t in thresholds}
    out.update(median_abs_error=float(np.median(err)), max_abs_error=float(err.max()))
    return out


def feature_importances(pipeline) -> pd.Series:
    """Importancias de un árbol o bosque con nombres de columnas legibles."""
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    names = [n.split("__", 1)[1] for n in names]
    return pd.Series(pipeline.named_steps["model"].feature_importances_, index=names)


def metrics_table(results: dict) -> pd.DataFrame:
    """Convierte el diccionario de resultados de entrenamiento en una tabla."""
    rows = []
    for key, res in results.items():
        rows.append({
            "model": key,
            "label": MODEL_LABELS.get(key, key),
            "test_mae": res["test"]["mae"],
            "test_rmse": res["test"]["rmse"],
            "test_r2": res["test"]["r2"],
            "train_rmse": res.get("train", {}).get("rmse", np.nan),
            "train_r2": res.get("train", {}).get("r2", np.nan),
            "cv_rmse_mean": res.get("cv_rmse_mean", np.nan),
            "cv_rmse_std": res.get("cv_rmse_std", np.nan),
        })
    return pd.DataFrame(rows).sort_values("test_rmse").reset_index(drop=True)


def save_figure(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_metric_comparison(table: pd.DataFrame, out: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (col, title) in zip(axes, [("test_mae", "MAE (min)"),
                                       ("test_rmse", "RMSE (min)"),
                                       ("test_r2", "R²")]):
        colors = [COLORS.get(m, "#888") for m in table["model"]]
        bars = ax.bar(table["label"].str.replace(" Regressor", ""), table[col], color=colors)
        ax.set_title(title, color=NAVY, fontweight="bold")
        ax.bar_label(bars, fmt="%.2f", fontsize=9)
        ax.tick_params(axis="x", rotation=20, labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Comparacion de modelos en el conjunto de prueba", color=NAVY, fontweight="bold")
    fig.tight_layout()
    return save_figure(fig, out)


def plot_predictions(y_test, predictions: dict[str, np.ndarray], out: Path) -> Path:
    keys = [k for k in predictions if k != "baseline_mean"]
    fig, axes = plt.subplots(1, len(keys), figsize=(5 * len(keys), 4.5), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    lo, hi = float(np.min(y_test)), float(np.max(y_test))
    for ax, key in zip(axes, keys):
        ax.scatter(y_test, predictions[key], s=12, alpha=0.6, color=COLORS[key])
        ax.plot([lo, hi], [lo, hi], "--", color=NAVY, linewidth=1)
        ax.set_title(MODEL_LABELS[key], color=NAVY, fontweight="bold")
        ax.set_xlabel("time_min real")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("time_min predicho")
    fig.tight_layout()
    return save_figure(fig, out)


def plot_residuals(y_test, predictions: dict[str, np.ndarray], out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for key, pred in predictions.items():
        if key == "baseline_mean":
            continue
        ax.hist(np.asarray(y_test) - pred, bins=35, alpha=0.45, label=MODEL_LABELS[key],
                color=COLORS[key])
    ax.axvline(0, color=NAVY, linestyle="--")
    ax.set_xlabel("Residuo (real - predicho) en minutos")
    ax.set_ylabel("Frecuencia")
    ax.set_title("Distribucion de residuos", color=NAVY, fontweight="bold")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    return save_figure(fig, out)


def plot_feature_importance(importances: pd.Series, title: str, out: Path) -> Path:
    imp = importances.sort_values()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(imp.index, imp.values, color="#27AE60")
    ax.set_title(title, color=NAVY, fontweight="bold")
    ax.set_xlabel("Importancia (reduccion de impureza)")
    ax.spines[["top", "right"]].set_visible(False)
    return save_figure(fig, out)


def plot_depth_curve(depths, train_scores, cv_scores, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(depths, train_scores, "o-", label="Entrenamiento", color="#E67E22")
    ax.plot(depths, cv_scores, "s-", label="Validacion cruzada", color=NAVY)
    ax.set_xlabel("max_depth del arbol")
    ax.set_ylabel("RMSE (min)")
    ax.set_title("Decision Tree: sobreajuste segun profundidad", color=NAVY, fontweight="bold")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    return save_figure(fig, out)


def default_figure_path(name: str) -> Path:
    return config.FIGURES_DIR / name
