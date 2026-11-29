"""Aprendizaje no supervisado: PCA y K-Means sobre jornadas de entrega.

Unidad de analisis: la *jornada* (no la entrega individual), tal como se
establecio en el documento de herramientas: "agrupar jornadas segun
distancia, duracion, paradas y horario".

Variables: ``total_distance_km``, ``total_time_min``, ``n_stops``,
``start_hour`` y ``total_packages``. Se estandarizan antes de PCA y K-Means
porque ambas tecnicas dependen de distancias euclidianas.

Uso::

    python -m backend.features.machine_learning.clustering
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from backend.features.machine_learning import config
from backend.features.machine_learning.preprocessing import load_csv

K_RANGE = range(2, 11)
NAVY = "#1B3A5C"
CLUSTER_COLORS = ["#2E86C1", "#E67E22", "#27AE60", "#8E44AD", "#C0392B", "#16A085",
                  "#D4AC0D", "#7F8C8D", "#34495E", "#E84393"]
SIZE_LABELS = {
    2: ["Jornadas cortas", "Jornadas largas"],
    3: ["Jornadas cortas", "Jornadas intermedias", "Jornadas largas"],
    4: ["Jornadas cortas", "Jornadas intermedias-bajas", "Jornadas intermedias-altas",
        "Jornadas largas"],
}


def journey_matrix(journeys: pd.DataFrame) -> pd.DataFrame:
    absent = [c for c in config.CLUSTER_FEATURES if c not in journeys.columns]
    if absent:
        raise ValueError(f"Faltan columnas para clustering: {absent}")
    X = journeys[config.CLUSTER_FEATURES].astype(float)
    if X.isna().any().any():
        raise ValueError("Las variables de clustering no deben contener faltantes")
    if len(X) < max(K_RANGE) + 1:
        raise ValueError("Se requieren mas jornadas que el maximo de clusters evaluado")
    return X


# --------------------------------------------------------------------------
# PCA
# --------------------------------------------------------------------------
def run_pca(X: pd.DataFrame, seed: int = config.RANDOM_SEED) -> dict:
    pipe = Pipeline([("scaler", StandardScaler()),
                     ("pca", PCA(random_state=seed))]).fit(X)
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


# --------------------------------------------------------------------------
# K-Means
# --------------------------------------------------------------------------
def evaluate_k(X: pd.DataFrame, k_values=K_RANGE, seed: int = config.RANDOM_SEED) -> pd.DataFrame:
    Xs = StandardScaler().fit_transform(X)
    rows = []
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(Xs)
        rows.append({"k": k, "inertia": float(km.inertia_),
                     "silhouette": float(silhouette_score(Xs, km.labels_))})
    return pd.DataFrame(rows)


def choose_k(k_table: pd.DataFrame, max_k: int = 6) -> int:
    """Regla documentada: el K con mayor silueta entre 2 y ``max_k``.

    Se limita a 6 grupos para que los clusters sigan siendo interpretables
    con solo 300 jornadas. El metodo del codo se usa como verificacion visual.
    """
    candidates = k_table[k_table["k"] <= max_k]
    return int(candidates.loc[candidates["silhouette"].idxmax(), "k"])


def fit_kmeans(X: pd.DataFrame, k: int, seed: int = config.RANDOM_SEED) -> Pipeline:
    if not isinstance(k, (int, np.integer)) or k < 2:
        raise ValueError("k debe ser un entero mayor o igual a 2")
    return Pipeline([("scaler", StandardScaler()),
                     ("kmeans", KMeans(n_clusters=k, n_init=20, random_state=seed))]).fit(X)


def cluster_profiles(X: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Promedio de cada variable por cluster y nombre interpretativo.

    Los clusters se ordenan por duracion media (``total_time_min``) para que
    el nombre asignado sea reproducible.
    """
    prof = X.assign(cluster=labels).groupby("cluster").mean()
    prof["n_journeys"] = pd.Series(labels).value_counts().sort_index()
    order = prof["total_time_min"].rank(method="first").astype(int) - 1
    k = len(prof)
    names = SIZE_LABELS.get(k)
    prof["profile_name"] = [names[o] if names else f"Grupo {o + 1} por duracion"
                            for o in order]
    return prof.round(2)


# --------------------------------------------------------------------------
# Graficas
# --------------------------------------------------------------------------
def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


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
    return _save(fig, out)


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
    return _save(fig, out)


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
    return _save(fig, out)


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
    return _save(fig, out)


# --------------------------------------------------------------------------
# Orquestacion
# --------------------------------------------------------------------------
def run_unsupervised(
    data_path: Path = config.PROCESSED_JOURNEYS_PATH,
    models_dir: Path = config.MODELS_DIR,
    reports_dir: Path = config.REPORTS_DIR,
    figures_dir: Path = config.FIGURES_DIR,
    save: bool = True,
    seed: int = config.RANDOM_SEED,
) -> dict:
    journeys = load_csv(data_path)
    X = journey_matrix(journeys)

    pca_res = run_pca(X, seed)
    k_table = evaluate_k(X, seed=seed)
    k = choose_k(k_table)
    km_pipe = fit_kmeans(X, k, seed)
    labels = km_pipe.named_steps["kmeans"].labels_
    profiles = cluster_profiles(X, labels)

    summary = {
        "n_journeys": int(len(X)),
        "features": config.CLUSTER_FEATURES,
        "pca": {
            "explained_variance_ratio": pca_res["explained_variance_ratio"],
            "cumulative_variance": pca_res["cumulative_variance"],
            "components_for_80pct": pca_res["components_for_80pct"],
            "loadings": pca_res["loadings"].round(4).to_dict(),
        },
        "kmeans": {
            "k_evaluation": k_table.round(4).to_dict(orient="records"),
            "chosen_k": k,
            "selection_rule": "maximo coeficiente de silueta con K entre 2 y 6",
            "silhouette": float(k_table.loc[k_table["k"] == k, "silhouette"].iloc[0]),
            "profiles": profiles.reset_index().to_dict(orient="records"),
        },
    }

    if save:
        models_dir, reports_dir, figures_dir = Path(models_dir), Path(reports_dir), Path(figures_dir)
        models_dir.mkdir(parents=True, exist_ok=True)
        reports_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(pca_res["pipeline"], models_dir / "pca_journeys.joblib", compress=3)
        joblib.dump(km_pipe, models_dir / "kmeans_journeys.joblib", compress=3)
        (models_dir / "unsupervised_metadata.json").write_text(json.dumps(summary, indent=2),
                                                               encoding="utf-8")
        (reports_dir / "unsupervised_results.json").write_text(json.dumps(summary, indent=2),
                                                               encoding="utf-8")
        profiles.to_csv(reports_dir / "kmeans_profiles.csv")
        journeys.assign(cluster=labels, pc1=pca_res["scores"][:, 0],
                        pc2=pca_res["scores"][:, 1]).to_csv(
            reports_dir / "journeys_with_clusters.csv", index=False)
        plot_pca_variance(pca_res["explained_variance_ratio"], figures_dir / "pca_variance.png")
        plot_loadings(pca_res["loadings"], figures_dir / "pca_loadings.png")
        plot_elbow(k_table, k, figures_dir / "kmeans_elbow_silhouette.png")
        plot_clusters_pca(pca_res["scores"], labels, profiles, figures_dir / "kmeans_clusters_pca.png")

    summary["profiles_table"] = profiles
    summary["k_table"] = k_table
    return summary


if __name__ == "__main__":
    res = run_unsupervised()
    print("Varianza explicada:", np.round(res["pca"]["explained_variance_ratio"], 4))
    print("Componentes para 80 %:", res["pca"]["components_for_80pct"])
    print(res["k_table"].round(4).to_string(index=False))
    print("K elegido:", res["kmeans"]["chosen_k"])
    print(res["profiles_table"].to_string())
