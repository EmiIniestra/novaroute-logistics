"""Analisis exploratorio reutilizable (lo invoca notebooks/01_exploratory_analysis.ipynb).

Uso::

    python -m backend.features.machine_learning.eda
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from backend.features.machine_learning import config
from backend.features.machine_learning.preprocessing import VALID_RANGES, load_csv, quality_report

NAVY = "#1B3A5C"
BLUE = "#2E86C1"
NUMERIC_EDA = ["distance_km", "base_time_min", "hops", "departure_hour", "package_count",
               "package_weight_kg", "time_min"]


def missing_table(df: pd.DataFrame) -> pd.DataFrame:
    miss = df.isna().sum()
    return pd.DataFrame({"faltantes": miss, "porcentaje": (miss / len(df) * 100).round(2)})


def range_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col, (lo, hi) in VALID_RANGES.items():
        s = df[col].dropna()
        rows.append({"variable": col, "min_observado": s.min(), "max_observado": s.max(),
                     "media": round(s.mean(), 2), "desv_est": round(s.std(), 2),
                     "rango_valido": f"[{lo}, {hi}]",
                     "fuera_de_rango": int(((s < lo) | (s > hi)).sum())})
    return pd.DataFrame(rows)


def categorical_table(df: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for col in ["traffic_level", "weather", "destination_node", "day_of_week"]:
        vc = df[col].value_counts(dropna=False)
        parts.append(pd.DataFrame({"variable": col, "categoria": vc.index.astype(str),
                                   "frecuencia": vc.values,
                                   "porcentaje": (vc.values / len(df) * 100).round(2)}))
    return pd.concat(parts, ignore_index=True)


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_distributions(df: pd.DataFrame, out: Path) -> Path:
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.5))
    for ax, col in zip(axes.flat, NUMERIC_EDA):
        ax.hist(df[col].dropna(), bins=25, color=BLUE, edgecolor="white")
        ax.set_title(col, color=NAVY, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
    axes.flat[-1].axis("off")
    fig.suptitle("Distribucion de variables numericas (dataset crudo)", color=NAVY,
                 fontweight="bold")
    fig.tight_layout()
    return _save(fig, out)


def plot_target_by_category(df: pd.DataFrame, out: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    groups = [("traffic_level", config.TRAFFIC_LEVELS),
              ("weather", config.WEATHER_TYPES),
              ("package_count", sorted(df["package_count"].unique()))]
    for ax, (col, order) in zip(axes, groups):
        data = [df.loc[df[col] == c, "time_min"].dropna() for c in order]
        ax.boxplot(data, tick_labels=[str(c) for c in order], patch_artist=True,
                   boxprops={"facecolor": "#D6EAF8"}, medianprops={"color": NAVY})
        ax.set_title(f"time_min por {col}", color=NAVY, fontweight="bold")
        ax.set_ylabel("time_min")
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _save(fig, out)


def plot_correlation(df: pd.DataFrame, out: Path) -> Path:
    corr = df[NUMERIC_EDA + ["stop_order", "day_of_week"]].corr()
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Matriz de correlacion de Pearson", color=NAVY, fontweight="bold")
    return _save(fig, out)


def plot_scatter_target(df: pd.DataFrame, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = {"low": "#27AE60", "medium": "#E67E22", "high": "#C0392B"}
    for level, color in colors.items():
        m = df["traffic_level"] == level
        ax.scatter(df.loc[m, "base_time_min"], df.loc[m, "time_min"], s=10, alpha=0.5,
                   color=color, label=level)
    ax.plot([0, 30], [0, 30], "--", color=NAVY, linewidth=1, label="time_min = base_time_min")
    ax.set_xlabel("base_time_min (tiempo nominal del grafo)")
    ax.set_ylabel("time_min (tiempo observado)")
    ax.set_title("Tiempo observado vs tiempo nominal", color=NAVY, fontweight="bold")
    ax.legend(title="traffic_level")
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, out)


def run_eda(raw_path: Path = config.RAW_DELIVERIES_PATH,
            figures_dir: Path = config.FIGURES_DIR,
            reports_dir: Path = config.REPORTS_DIR,
            save: bool = True) -> dict:
    df = load_csv(raw_path)
    report = quality_report(df)
    tables = {"missing": missing_table(df), "ranges": range_table(df),
              "categorical": categorical_table(df),
              "describe": df[NUMERIC_EDA].describe().T.round(2),
              "target_by_traffic": df.groupby("traffic_level")["time_min"]
              .agg(["count", "mean", "median", "std"]).round(2),
              "target_by_weather": df.groupby("weather", dropna=False)["time_min"]
              .agg(["count", "mean", "median", "std"]).round(2),
              "correlation_with_target": df[NUMERIC_EDA + ["stop_order", "day_of_week"]]
              .corr()["time_min"].drop("time_min").sort_values(ascending=False).round(3)}
    if save:
        figures_dir, reports_dir = Path(figures_dir), Path(reports_dir)
        plot_distributions(df, figures_dir / "eda_distributions.png")
        plot_target_by_category(df, figures_dir / "eda_target_by_category.png")
        plot_correlation(df, figures_dir / "eda_correlation.png")
        plot_scatter_target(df, figures_dir / "eda_time_vs_base.png")
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "eda_quality_report.json").write_text(json.dumps(report, indent=2),
                                                             encoding="utf-8")
        tables["ranges"].to_csv(reports_dir / "eda_ranges.csv", index=False)
    return {"quality": report, **tables}


if __name__ == "__main__":
    res = run_eda()
    print(json.dumps(res["quality"], indent=2))
    for key in ("missing", "ranges", "target_by_traffic", "target_by_weather",
                "correlation_with_target"):
        print(f"\n== {key}\n{res[key]}")
