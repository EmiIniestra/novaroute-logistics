"""K-Means sobre jornadas: selección de K, ajuste y perfiles de los grupos.

Regla de selección: el K con mayor coeficiente de silueta entre 2 y 6; el
método del codo se usa como verificación visual.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from backend.features.machine_learning import config
from backend.features.machine_learning.evaluation import NAVY, save_figure

NAME = "kmeans"
K_RANGE = range(2, config.MAX_K_EVALUATED + 1)
MAX_K_CHOSEN = 6
CLUSTER_COLORS = ["#2E86C1", "#E67E22", "#27AE60", "#8E44AD", "#C0392B", "#16A085",
                  "#D4AC0D", "#7F8C8D", "#34495E", "#E84393"]
SIZE_LABELS = {
    2: ["Jornadas cortas", "Jornadas largas"],
    3: ["Jornadas cortas", "Jornadas intermedias", "Jornadas largas"],
    4: ["Jornadas cortas", "Jornadas intermedias-bajas", "Jornadas intermedias-altas",
        "Jornadas largas"],
}


def evaluate_k(X: pd.DataFrame, k_values=K_RANGE, seed: int = config.RANDOM_SEED) -> pd.DataFrame:
    """Inercia y silueta para cada K evaluado."""
    Xs = StandardScaler().fit_transform(X)
    rows = []
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(Xs)
        rows.append({"k": k, "inertia": float(km.inertia_),
                     "silhouette": float(silhouette_score(Xs, km.labels_))})
    return pd.DataFrame(rows)


def choose_k(k_table: pd.DataFrame, max_k: int = MAX_K_CHOSEN) -> int:
    """El K con mayor silueta entre 2 y ``max_k`` (grupos interpretables con 300 jornadas)."""
    candidates = k_table[k_table["k"] <= max_k]
    return int(candidates.loc[candidates["silhouette"].idxmax(), "k"])


def build_pipeline(k: int, seed: int = config.RANDOM_SEED) -> Pipeline:
    if not isinstance(k, (int, np.integer)) or k < 2:
        raise ValueError("k debe ser un entero mayor o igual a 2")
    return Pipeline([("scaler", StandardScaler()),
                     ("kmeans", KMeans(n_clusters=k, n_init=20, random_state=seed))])


def fit_kmeans(X: pd.DataFrame, k: int, seed: int = config.RANDOM_SEED) -> Pipeline:
    return build_pipeline(k, seed).fit(X)


def cluster_profiles(X: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Promedio de cada variable por cluster y nombre interpretativo.

    Los clusters se ordenan por duración media (``total_time_min``) para que el
    nombre asignado sea reproducible.
    """
    prof = X.assign(cluster=labels).groupby("cluster").mean()
    prof["n_journeys"] = pd.Series(labels).value_counts().sort_index()
    order = prof["total_time_min"].rank(method="first").astype(int) - 1
    names = SIZE_LABELS.get(len(prof))
    prof["profile_name"] = [names[o] if names else f"Grupo {o + 1} por duracion" for o in order]
    return prof.round(2)


def plot_elbow(k_table: pd.DataFrame, chosen_k: int, out: Path) -> Path:
    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ax1.plot(k_table["k"], k_table["inertia"], "o-", color=NAVY, label="Inercia")
    ax1.set_xlabel("Numero de clusters (K)")
    ax1.set_ylabel("Inercia (suma de distancias al cuadrado)", color=NAVY)
    ax2 = ax1.twinx()
    ax2.plot(k_table["k"], k_table["silhouette"], "s--", color="#E67E22", label="Silueta")
    ax2.set_ylabel("Coeficiente de silueta", color="#E67E22")
    ax1.axvline(chosen_k, color="#27AE60", linestyle=":", linewidth=2)
    ax1.text(chosen_k + 0.1, ax1.get_ylim()[1] * 0.95, f"K = {chosen_k}", color="#27AE60")
    ax1.set_title("Metodo del codo y silueta", color=NAVY, fontweight="bold")
    return save_figure(fig, out)


def plot_clusters_pca(scores, labels, profiles: pd.DataFrame, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for c in sorted(np.unique(labels)):
        m = labels == c
        ax.scatter(scores[m, 0], scores[m, 1], s=18, alpha=0.75, color=CLUSTER_COLORS[c],
                   label=f"{c}: {profiles.loc[c, 'profile_name']} (n={int(profiles.loc[c, 'n_journeys'])})")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("Clusters de jornadas proyectados en PCA", color=NAVY, fontweight="bold")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    return save_figure(fig, out)
