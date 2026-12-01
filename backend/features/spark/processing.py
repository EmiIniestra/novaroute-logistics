"""Demostracion LIMITADA de PySpark para NovaRoute Logistics.

Objetivo academico: mostrar lectura, limpieza, transformacion y agregacion
con la API de DataFrames de Spark sobre el dataset crudo de entregas.
PySpark NO sustituye a Pandas ni a scikit-learn en el proyecto: con ~1 700
filas el procesamiento distribuido no aporta rendimiento, pero permite
practicar el modelo de programacion que se usaria con volumenes grandes.

Notas de entorno (Windows):
- Requiere Java 8, 11 o 17 (PySpark 3.5). Se probo con Java 8.
- Sin ``winutils.exe`` Spark no puede *escribir* archivos en Windows, por
  eso los resultados se convierten a Pandas y se guardan con Pandas.

Uso::

    python -m backend.features.spark.processing
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pandas as pd

from backend.features.machine_learning import config

os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

from pyspark.sql import DataFrame, SparkSession  # noqa: E402
from pyspark.sql import functions as F  # noqa: E402
from pyspark.sql.types import (  # noqa: E402
    BooleanType, DoubleType, IntegerType, StringType, StructField, StructType,
)

DELIVERY_SCHEMA = StructType([
    StructField("delivery_id", StringType(), False),
    StructField("journey_id", StringType(), False),
    StructField("journey_date", StringType(), True),
    StructField("day_of_week", IntegerType(), True),
    StructField("stop_order", IntegerType(), True),
    StructField("origin_node", StringType(), True),
    StructField("destination_node", StringType(), True),
    StructField("distance_km", DoubleType(), True),
    StructField("base_time_min", DoubleType(), True),
    StructField("hops", IntegerType(), True),
    StructField("departure_hour", IntegerType(), True),
    StructField("traffic_level", StringType(), True),
    StructField("weather", StringType(), True),
    StructField("package_count", IntegerType(), True),
    StructField("package_weight_kg", DoubleType(), True),
    StructField("time_min", DoubleType(), True),
    StructField("is_synthetic", BooleanType(), True),
])


def create_session(app_name: str = "NovaRoutePySparkProcessing") -> SparkSession:
    return (SparkSession.builder.master("local[2]").appName(app_name)
            .config("spark.sql.shuffle.partitions", "4")
            .config("spark.ui.enabled", "false")
            .getOrCreate())


def read_deliveries(spark: SparkSession, path: Path = config.RAW_DELIVERIES_PATH) -> DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No existe el archivo de datos: {path}")
    return spark.read.csv(str(path), header=True, schema=DELIVERY_SCHEMA)


def clean(df: DataFrame) -> DataFrame:
    """Limpieza equivalente a la de Pandas, mas imputacion simple para el demo.

    1. Elimina duplicados exactos.
    2. Elimina filas sin objetivo o con tiempos/distancias no positivos.
    3. Imputa ``weather`` faltante como ``"unknown"`` (categoria explicita).
    4. Imputa ``package_weight_kg`` faltante con la mediana (aproximada).
    """
    df = df.dropDuplicates()
    df = df.filter(F.col("time_min").isNotNull() & (F.col("time_min") > 0)
                   & (F.col("distance_km") > 0))
    median_weight = df.approxQuantile("package_weight_kg", [0.5], 0.0)[0]
    return df.fillna({"weather": "unknown", "package_weight_kg": median_weight})


def transform(df: DataFrame) -> DataFrame:
    """Agrega variables derivadas."""
    return (df
            .withColumn("speed_kmh", F.round(F.col("distance_km") / (F.col("time_min") / 60), 2))
            .withColumn("delay_min", F.round(F.col("time_min") - F.col("base_time_min"), 2))
            .withColumn("is_peak_hour", F.col("departure_hour").isin(8, 9, 13, 14, 18, 19)))


def aggregate(df: DataFrame) -> dict[str, DataFrame]:
    by_traffic = (df.groupBy("traffic_level")
                  .agg(F.count("*").alias("deliveries"),
                       F.round(F.avg("time_min"), 2).alias("avg_time_min"),
                       F.round(F.avg("delay_min"), 2).alias("avg_delay_min"),
                       F.round(F.avg("speed_kmh"), 2).alias("avg_speed_kmh"))
                  .orderBy("avg_time_min"))
    by_weather = (df.groupBy("weather")
                  .agg(F.count("*").alias("deliveries"),
                       F.round(F.avg("time_min"), 2).alias("avg_time_min"),
                       F.round(F.avg("delay_min"), 2).alias("avg_delay_min"))
                  .orderBy("weather"))
    by_client = (df.groupBy("destination_node")
                 .agg(F.count("*").alias("deliveries"),
                      F.round(F.avg("distance_km"), 2).alias("avg_distance_km"),
                      F.round(F.avg("time_min"), 2).alias("avg_time_min"),
                      F.sum("package_count").alias("packages"))
                 .orderBy("destination_node"))
    by_journey = (df.groupBy("journey_id")
                  .agg(F.count("*").alias("stops"),
                       F.round(F.sum("distance_km"), 2).alias("delivery_distance_km"),
                       F.round(F.sum("time_min"), 2).alias("delivery_time_min"))
                  .orderBy(F.desc("delivery_time_min")).limit(5))
    return {"by_traffic": by_traffic, "by_weather": by_weather,
            "by_client": by_client, "top5_longest_journeys": by_journey}


def to_pandas(df: DataFrame) -> pd.DataFrame:
    """Convierte un DataFrame pequeno de Spark a Pandas usando ``collect``."""
    return pd.DataFrame([row.asDict() for row in df.collect()], columns=df.columns)


def run_demo(
    path: Path = config.RAW_DELIVERIES_PATH,
    reports_dir: Path = config.REPORTS_DIR,
    save: bool = True,
) -> dict:
    t0 = time.perf_counter()
    spark = create_session()
    try:
        raw = read_deliveries(spark, path)
        raw_count = raw.count()
        raw_nulls = {c: raw.filter(F.col(c).isNull()).count() for c in ("weather", "package_weight_kg")}
        cleaned = clean(raw)
        transformed = transform(cleaned)
        transformed.cache()
        clean_count = transformed.count()
        # Se usa collect() en lugar de toPandas(): PySpark 3.5 importa distutils
        # en toPandas, modulo que ya no existe en Python 3.12+.
        tables = {k: to_pandas(v) for k, v in aggregate(transformed).items()}
        spark_version = spark.version
    finally:
        spark.stop()
    elapsed = time.perf_counter() - t0

    summary = {
        "spark_version": spark_version,
        "master": "local[2]",
        "raw_rows": raw_count,
        "raw_missing": raw_nulls,
        "rows_after_cleaning": clean_count,
        "duplicates_removed": raw_count - clean_count,
        "elapsed_seconds": round(elapsed, 2),
        "tables": {k: v.to_dict(orient="records") for k, v in tables.items()},
    }
    if save:
        reports_dir = Path(reports_dir)
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "pyspark_demo_results.json").write_text(
            json.dumps(summary, indent=2, default=str), encoding="utf-8")
        for name, table in tables.items():
            table.to_csv(reports_dir / f"pyspark_{name}.csv", index=False)
    summary["dataframes"] = tables
    return summary


if __name__ == "__main__":
    res = run_demo()
    print(f"Spark {res['spark_version']} | filas crudas={res['raw_rows']} "
          f"| despues de limpieza={res['rows_after_cleaning']} | {res['elapsed_seconds']} s")
    print("Faltantes en crudo:", res["raw_missing"])
    for name, table in res["dataframes"].items():
        print(f"\n== {name}")
        print(table.to_string(index=False))
