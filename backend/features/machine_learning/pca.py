"""PCA sobre jornadas: reducción de dimensionalidad y varianza explicada.

Variables estandarizadas: total_distance_km, total_time_min, n_stops,
start_hour y total_packages (``config.CLUSTER_FEATURES``).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from backend.features.machine_learning import config
from backend.features.machine_learning.evaluation import NAVY, save_figure

NAME = "pca"


def build_pipeline(seed: int = config.RANDOM_SEED) -> Pipeline:
    return Pipeline([("scaler", StandardScaler()), ("pca", PCA(random_state=seed))])


def run_pca(X: pd.DataFrame, seed: int = config.RANDOM_SEED) -> dict:
    """Ajusta PCA y devuelve varianza explicada, cargas y coordenadas."""
    pipe = build_pipeline(seed).fit(X)
    pca = pipe.named_steps["pca"]
    ratio = pca.explained_variance_ratio_
    loadings = pd.DataFrame(pca.components_.T, index=X.columns,
                            columns=[f"PC{i + 1}" for i in range(len(ratio))])
    n_80 = int(np.searchsorted(np.cumsum(ratio), 0.80) + 1)
    return {
        "pipeline": pipe,
        "explained_variance_ratio": ratio.tolist(),
        "cumulative_variance": np.cumsum(ratio).tolist(),
        "components_for_80pct": n_80,
        "loadings": loadings,
        "scores": pipe.transform(X),
    }


def plot_pca_variance(ratio, out: Path) -> Path:
    idx = np.arange(1, len(ratio) + 1)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(idx, ratio, color="#2E86C1", label="Varianza individual")
    ax.plot(idx, np.cumsum(ratio), "o-", color=NAVY, label="Varianza acumulada")
    ax.axhline(0.8, linestyle="--", color="#C0392B", linewidth=1, label="80 %")
    for i, r in zip(idx, ratio):
        ax.text(i, r + 0.01, f"{r:.1%}", ha="center", fontsize=8)
    ax.set_xticks(idx, [f"PC{i}" for i in idx])
    ax.set_ylabel("Proporcion de varianza")
    ax.set_title("PCA: varianza explicada por componente", color=NAVY, fontweight="bold")
    ax.legend(loc="center right")
    ax.spines[["top", "right"]].set_visible(False)
    return save_figure(fig, out)


def plot_loadings(loadings: pd.DataFrame, out: Path) -> Path:
    data = loadings[["PC1", "PC2"]]
    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(data.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(2), data.columns)
    ax.set_yticks(range(len(data)), data.index)
    for (i, j), v in np.ndenumerate(data.values):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Cargas de PC1 y PC2", color=NAVY, fontweight="bold")
    return save_figure(fig, out)
