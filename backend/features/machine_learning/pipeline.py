"""Ejecuta el flujo completo del modulo de ML en orden reproducible.

1. Genera los CSV crudos (semilla fija).
2. Limpia y genera los CSV procesados.
3. Entrena y evalua KNN, Decision Tree y Random Forest.
4. Ejecuta PCA y K-Means sobre jornadas.

Uso::

    python -m backend.features.machine_learning.pipeline
"""

from backend.features.machine_learning import clustering, data_generator, preprocessing, train_models


def run_all() -> dict:
    raw = data_generator.save_raw_datasets()
    processed = preprocessing.build_processed_datasets()
    supervised = train_models.train_all()
    unsupervised = clustering.run_unsupervised()
    return {"raw": raw, "processed": processed, "supervised": supervised,
            "unsupervised": unsupervised}


if __name__ == "__main__":
    out = run_all()
    print(out["supervised"]["table"].round(3).to_string(index=False))
    print("K elegido:", out["unsupervised"]["kmeans"]["chosen_k"])
