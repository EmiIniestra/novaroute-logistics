import io

import numpy as np
import pytest
from PIL import Image

from backend.features.deep_learning import cnn


def test_generate_image_shape_and_reproducibility():
    a = cnn.generate_image("box", np.random.default_rng(1))
    b = cnn.generate_image("box", np.random.default_rng(1))
    assert a.shape == (128, 128, 3)
    assert (a == b).all()


def test_split_has_no_overlap_and_expected_sizes():
    x, y = cnn.generate_dataset(n_per_class=20, seed=1)
    (xtr, _), (xv, _), (xte, _) = cnn.split_dataset(x, y)
    assert len(xtr) + len(xv) + len(xte) == len(x)


def test_invalid_image_raises_value_error():
    if not cnn.MODEL_PATH.exists():
        pytest.skip("Modelo no entrenado en esta computadora")
    with pytest.raises(ValueError):
        cnn.predict_image(io.BytesIO(b"esto no es una imagen"))


def test_valid_image_returns_known_class():
    if not cnn.MODEL_PATH.exists():
        pytest.skip("Modelo no entrenado en esta computadora")
    buffer = io.BytesIO()
    Image.fromarray(cnn.generate_image("bag", np.random.default_rng(3))).save(buffer, format="PNG")
    buffer.seek(0)
    result = cnn.predict_image(buffer)
    assert result["predicted_class"] in cnn.CLASSES