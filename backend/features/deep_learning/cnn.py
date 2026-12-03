"""CNN complementaria: clasificacion de paquetes (box, envelope, bag).

Las imagenes son SINTETICAS (formas dibujadas con ruido y variaciones),
generadas con semilla fija. No son fotografias reales. Las metricas
obtenidas solo describen este experimento sintetico.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

CLASSES = ["box", "envelope", "bag"]
IMG_SIZE = 128
MODEL_DIR = Path(__file__).resolve().parents[3] / "models" / "cnn"
MODEL_PATH = MODEL_DIR / "cnn_packages.keras"
METRICS_PATH = MODEL_DIR / "cnn_metrics.json"


def _random_color(rng, low, high):
    return tuple(int(c) for c in rng.integers(low, high, size=3))


def generate_image(class_name, rng):
    """Dibuja una imagen sintetica de la clase indicada."""
    bg = _random_color(rng, 200, 256)
    img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), bg)
    draw = ImageDraw.Draw(img)
    cx = int(rng.integers(54, 75))
    cy = int(rng.integers(54, 75))

    if class_name == "box":
        w = int(rng.integers(40, 60))
        h = int(rng.integers(40, 60))
        x0, y0, x1, y1 = cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2
        draw.rectangle([x0, y0, x1, y1], fill=_random_color(rng, 120, 190), outline=(60, 40, 20), width=3)
        draw.line([(cx, y0), (cx, y1)], fill=(220, 200, 150), width=4)
    elif class_name == "envelope":
        w = int(rng.integers(70, 95))
        h = int(rng.integers(40, 55))
        x0, y0, x1, y1 = cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2
        draw.rectangle([x0, y0, x1, y1], fill=_random_color(rng, 235, 256), outline=(90, 90, 90), width=2)
        draw.line([(x0, y0), (cx, cy), (x1, y0)], fill=(90, 90, 90), width=2)
    else:  # bag
        w = int(rng.integers(45, 65))
        h = int(rng.integers(55, 75))
        x0, y0, x1, y1 = cx - w // 2, cy - h // 2 + 10, cx + w // 2, cy + h // 2 + 10
        draw.polygon([(x0 + 6, y0), (x1 - 6, y0), (x1, y1), (x0, y1)],
                     fill=_random_color(rng, 40, 140), outline=(20, 20, 20))
        draw.arc([cx - 15, y0 - 25, cx + 15, y0 + 10], 180, 360, fill=(20, 20, 20), width=3)

    arr = np.asarray(img, dtype=np.float32)
    arr += rng.normal(0, 8, arr.shape)  # ruido
    return np.clip(arr, 0, 255).astype(np.uint8)


def generate_dataset(n_per_class=300, seed=42):
    rng = np.random.default_rng(seed)
    images, labels = [], []
    for idx, name in enumerate(CLASSES):
        for _ in range(n_per_class):
            images.append(generate_image(name, rng))
            labels.append(idx)
    x = np.stack(images)
    y = np.array(labels)
    order = rng.permutation(len(x))
    return x[order], y[order]


def split_dataset(x, y):
    """70% train, 15% validation, 15% test, sin imagenes repetidas entre conjuntos."""
    n = len(x)
    n_train, n_val = int(n * 0.70), int(n * 0.15)
    return (
        (x[:n_train], y[:n_train]),
        (x[n_train:n_train + n_val], y[n_train:n_train + n_val]),
        (x[n_train + n_val:], y[n_train + n_val:]),
    )


def build_model():
    from tensorflow import keras
    from tensorflow.keras import layers

    model = keras.Sequential([
        layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
        layers.Rescaling(1.0 / 255),
        layers.Conv2D(16, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dropout(0.3),
        layers.Dense(64, activation="relu"),
        layers.Dense(len(CLASSES), activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def train_and_evaluate(n_per_class=300, epochs=8, seed=42):
    """Entrena, evalua con el conjunto de test y guarda modelo y metricas reales."""
    import tensorflow as tf
    from sklearn.metrics import confusion_matrix

    tf.keras.utils.set_random_seed(seed)
    x, y = generate_dataset(n_per_class, seed)
    (x_tr, y_tr), (x_val, y_val), (x_te, y_te) = split_dataset(x, y)

    model = build_model()
    model.fit(x_tr, y_tr, validation_data=(x_val, y_val), epochs=epochs, batch_size=32, verbose=2)

    probs = model.predict(x_te, verbose=0)
    pred = probs.argmax(axis=1)
    accuracy = float((pred == y_te).mean())
    matrix = confusion_matrix(y_te, pred, labels=list(range(len(CLASSES)))).tolist()

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_PATH)
    metrics = {
        "dataset": "SINTETICO (generado con semilla fija)",
        "classes": CLASSES,
        "image_size": IMG_SIZE,
        "n_total": int(len(x)),
        "n_train": int(len(x_tr)),
        "n_validation": int(len(x_val)),
        "n_test": int(len(x_te)),
        "epochs": epochs,
        "seed": seed,
        "test_accuracy": accuracy,
        "confusion_matrix": matrix,
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def load_metrics():
    if not METRICS_PATH.exists():
        return None
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def predict_image(file):
    """Clasifica una imagen (ruta o archivo). Lanza ValueError si no es valida
    o FileNotFoundError si el modelo aun no fue entrenado."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Modelo CNN no encontrado. Entrenalo primero.")
    try:
        img = Image.open(file)
        img.verify()
        if hasattr(file, "seek"):
            file.seek(0)
        img = Image.open(file).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    except Exception as error:
        raise ValueError("Imagen invalida o formato no soportado") from error

    from tensorflow import keras
    model = keras.models.load_model(MODEL_PATH)
    probs = model.predict(np.expand_dims(np.asarray(img, dtype=np.float32), 0), verbose=0)[0]
    best = int(probs.argmax())
    return {
        "predicted_class": CLASSES[best],
        "confidence": float(probs[best]),
        "probabilities": {c: float(p) for c, p in zip(CLASSES, probs)},
    }